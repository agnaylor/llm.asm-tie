#!/bin/sh
# 0-check.sh -- read-only: who is signed in, whether the subscription can be
# used, whether the resource providers the rig needs are registered, whether
# the VM sizes are offered to it in $LOCATION, and the vCPU quota. Creates
# and changes nothing. Exit status 1 if a provider is not registered.
. "$(dirname "$0")/config.sh"

echo "---- account ($AZURE_CONFIG_DIR)"
az account show --query '{subscription:name, id:id, state:state, user:user.name}' -o table
echo "---- resource providers"
bad=0
for p in Microsoft.Compute Microsoft.Storage Microsoft.Network; do
	st=$(az provider show --namespace "$p" --query registrationState -o tsv 2>/dev/null || echo unknown)
	echo "$p: $st"
	if [ "$st" != Registered ]; then
		bad=1
		echo "  not registered: creating its resources fails (as \"SubscriptionNotFound\" for a storage account)."
		echo "  Register it once:  az provider register --namespace $p --subscription $SUBSCRIPTION --wait"
	fi
done
if [ "$ARCH" = x64 ]; then
	echo "---- x64 sizes of \$VM_SIZES in $LOCATION (a Restrictions entry means: not available to this subscription)"
	for _s in $VM_SIZES; do
		az vm list-skus -l "$LOCATION" --resource-type virtualMachines --size "$_s" --all \
		   --query "[?name=='$_s'].{size:name, restrictions:join(',', restrictions[].reasonCode)}" -o tsv
	done
	echo "---- vCPU usage in $LOCATION"
	az vm list-usage -l "$LOCATION" \
	   --query "[?name.value=='cores' || contains(name.value, 'Dsv7') || contains(name.value, 'Dasv7') || contains(name.value, 'DSv5') || contains(name.value, 'DASv5')].{name:name.localizedValue, used:currentValue, limit:limit}" -o table
else
	echo "---- ARM64 D-series sizes in $LOCATION (a Restrictions entry means: not available to this subscription)"
	az vm list-skus -l "$LOCATION" --resource-type virtualMachines --size Standard_D2p --all \
	   --query "[].{size:name, restrictions:join(',', restrictions[].reasonCode)}" -o table
	echo "---- vCPU usage in $LOCATION"
	az vm list-usage -l "$LOCATION" \
	   --query "[?contains(name.value, 'cores') || contains(name.value, 'pls') || contains(name.value, 'DPS') || contains(name.value, 'Dps')].{name:name.localizedValue, used:currentValue, limit:limit}" -o table
fi
echo "---- 3-launch.sh would take: $(pick_size || true)"
case $(rg_ours && echo 0 || echo $?) in
0) echo "---- resource group $RG exists (this rig's):"; az resource list -g "$RG" --query '[].{name:name, type:type}' -o table ;;
1) echo "---- resource group $RG does not exist yet" ;;
*) echo "---- resource group $RG exists and is NOT this rig's: set RG= to another name" ;;
esac
exit $bad
