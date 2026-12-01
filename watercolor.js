var e=(e,t)=>{switch(t.length){case 0:return e;case 1:return t[0](e);case 2:return t[1](t[0](e));case 3:return t[2](t[1](t[0](e)));case 4:return t[3](t[2](t[1](t[0](e))));case 5:return t[4](t[3](t[2](t[1](t[0](e)))));case 6:return t[5](t[4](t[3](t[2](t[1](t[0](e))))));case 7:return t[6](t[5](t[4](t[3](t[2](t[1](t[0](e)))))));case 8:return t[7](t[6](t[5](t[4](t[3](t[2](t[1](t[0](e))))))));case 9:return t[8](t[7](t[6](t[5](t[4](t[3](t[2](t[1](t[0](e)))))))));default:{let n=e;for(let e=0,r=t.length;e<r;e++)n=t[e](n);return n}}},t=function(e,t){if(typeof e==`function`)return function(){return e(arguments)?t.apply(this,arguments):e=>t(e,...arguments)};switch(e){case 0:case 1:throw RangeError(`Invalid arity ${e}`);case 2:return function(e,n){return arguments.length>=2?t(e,n):function(n){return t(n,e)}};case 3:return function(e,n,r){return arguments.length>=3?t(e,n,r):function(r){return t(r,e,n)}};default:return function(){if(arguments.length>=e)return t.apply(this,arguments);let n=arguments;return function(e){return t(e,...n)}}}},n=e=>e,r=e=>()=>e,i=r(!0),a=r(null),o=r(void 0),s=o,c=[`line`,`column`,`sourceURL`,`originalLine`,`originalColumn`],l=e=>{let t=new Set(Reflect.ownKeys(e));if(e.constructor===Object)return t;if(e instanceof Error){t.delete(`stack`);for(let n of c)Object.prototype.propertyIsEnumerable.call(e,n)||t.delete(n)}let n=Object.getPrototypeOf(e),r=n;for(;r!==null&&r!==Object.prototype;){let e=Reflect.ownKeys(r);for(let n=0;n<e.length;n++)t.add(e[n]);r=Object.getPrototypeOf(r)}return t.has(`constructor`)&&typeof e.constructor==`function`&&n===e.constructor.prototype&&t.delete(`constructor`),t},u=new WeakSet,d=e=>new Uint8Array(e.buffer,e.byteOffset,e.byteLength),f=e=>e instanceof ArrayBuffer||typeof SharedArrayBuffer<`u`&&e instanceof SharedArrayBuffer,p=e=>{try{return new Uint8Array(e)}catch{return}},m=0,h=()=>{m++};function ee(e){return typeof e==`function`}function te(e){return typeof e==`object`&&!!e||ee(e)}var g=t(2,(e,t)=>te(e)&&t in e),_=`~effect/Hash`,v=e=>{switch(typeof e){case`number`:return oe(e);case`bigint`:return x(e.toString(10));case`string`:return x(e);case`function`:case`object`:if(e===null)break;if(e instanceof Date)return Number.isNaN(e.getTime())?x(`Invalid Date`):x(e.toISOString());if(e instanceof RegExp)return x(e.toString());{if(u.has(e))return ne(e);let t=fe.get(e);if(t!==void 0)return t;if(pe.has(e))return h(),x(`[Circular]`);pe.add(e);let n=m,r;try{if(ie(e))r=e[_]();else if(typeof e==`function`)r=ne(e);else if(f(e)){let t=p(e);r=t===void 0?ne(e):S(t)}else r=e instanceof DataView?S(d(e)):Array.isArray(e)||ArrayBuffer.isView(e)?S(e):e instanceof Map?ue(e):e instanceof Set?de(e):ce(e)}finally{pe.delete(e)}return n===m&&fe.set(e,r),r}}return b(re(x(String(e))))},ne=e=>(w.has(e)||w.set(e,b(Math.random()*4294967296|0)),w.get(e)),re=e=>(e^=e>>>16,e=Math.imul(e,2246822507),e^=e>>>13,e=Math.imul(e,3266489909),e^e>>>16),y=t(2,(e,t)=>re(Math.imul(e,2654435761)+Math.imul(t,2246822507))),b=e=>e&3221225471|e>>>1&1073741824,ie=e=>g(e,`~effect/Hash`)&&typeof e[`~effect/Hash`]==`function`,ae=new DataView(new ArrayBuffer(8)),oe=e=>{let t=e|0;return t===e?b(t):(ae.setFloat64(0,e===e?e:NaN),b(y(ae.getInt32(0),ae.getInt32(4))))},x=e=>{let t=5381,n=e.length;for(;n;)t=t*33^e.charCodeAt(--n);return b(t)},se=(e,t)=>{let n=12289;for(let r of t)n^=y(v(r),v(e[r]));return b(n)},ce=e=>se(e,l(e)),le=(e,t)=>n=>{let r=e;for(let e of n)r^=t(e);return b(r)},S=e=>{let t=6151;for(let n of e)t=y(t,v(n));return b(t)},ue=le(x(`Map`),([e,t])=>y(v(e),v(t))),C=x(`Set`),de=le(C,e=>y(C,v(e))),w=new WeakMap,fe=new WeakMap,pe=new WeakSet,T=`~effect/Equal`;function E(){return arguments.length===1?e=>D(e,arguments[0]):D(arguments[0],arguments[1])}function D(e,t){if(e===t)return!0;if(e==null||t==null)return!1;let n=typeof e;return n===typeof t?n===`number`&&e!==e&&t!==t?!0:n!==`object`&&n!==`function`||u.has(e)||u.has(t)?!1:O(e,t):!1}function O(e,t){let n=A.length;for(let r=n;r-->0;)if(A[r]===e&&j[r]===t)return!0;if(n)return k(e,t);let r=M.get(e);r||M.set(e,r=new WeakMap);let i=r.get(t);return i===void 0&&r.set(t,i=k(e,t)),i}function k(e,t){A.push(e),j.push(t);try{return me(e,t)}finally{A.pop(),j.pop()}}var A=[],j=[],M=new WeakMap;function me(e,t){if(v(e)!==v(t))return!1;if(e instanceof Date){if(!(t instanceof Date))return!1;let n=e.getTime(),r=t.getTime();return n===r||Number.isNaN(n)&&Number.isNaN(r)}if(e instanceof RegExp)return t instanceof RegExp&&e.toString()===t.toString();let n=F(e);if(n!==F(t)||typeof e==`function`&&!n)return!1;if(n)return e[T](t);if(Array.isArray(e))return!Array.isArray(t)||e.length!==t.length?!1:he(e,t);if(f(e)){if(!f(t)||e instanceof ArrayBuffer!=t instanceof ArrayBuffer)return!1;let n=p(e),r=p(t);return n!==void 0&&r!==void 0&&N(n,r)}if(ArrayBuffer.isView(e)){let n=e instanceof DataView;return!ArrayBuffer.isView(t)||e.byteLength!==t.byteLength||n!==t instanceof DataView?!1:n?N(d(e),d(t)):N(e,t)}return e instanceof Map?!(t instanceof Map)||e.size!==t.size?!1:ge(e,t,_e,ve):e instanceof Set?!(t instanceof Set)||e.size!==t.size?!1:ge(e,t,v,D):P(e,t)}function he(e,t){for(let n=0;n<e.length;n++)if(!D(e[n],t[n]))return!1;return!0}function N(e,t){if(e.length!==t.length)return!1;for(let n=0;n<e.length;n++)if(e[n]!==t[n])return!1;return!0}function P(e,t){let n=l(e),r=l(t);if(n.size!==r.size)return!1;for(let i of n)if(!r.has(i)||!D(e[i],t[i]))return!1;return!0}function ge(e,t,n,r){let i=new Map,a=0;for(let e of t){let t=n(e),r=i.get(t);r?r.push(e):i.set(t,[e]),a++}outer:for(let t of e){let e=i.get(n(t));if(e){for(let n=0;n<e.length;n++)if(r(t,e[n])){e[n]=e[e.length-1],e.pop(),a--;continue outer}}return!1}return a===0}var _e=e=>v(e[0]),ve=(e,t)=>D(e[0],t[0])&&D(e[1],t[1]),F=e=>g(e,`~effect/Equal`)&&typeof e[`~effect/Equal`]==`function`,I=Symbol.for(`~effect/Redactable`),ye=e=>g(e,I);function be(e){return ye(e)?xe(e):e}function xe(e){return e[I](globalThis[`~effect/Fiber/currentFiber`]?.context??we)}var Se=`~effect/Fiber/currentFiber`,Ce=new Map,we={"~effect/Context":{},base:Ce,depth:0,mapUnsafe:Ce,pipe(){return e(this,arguments)}};function L(e,t){let n=t?.space??0,r=new WeakSet,i=n?typeof n==`number`?` `.repeat(n):n:``,a=e=>i.repeat(e),o=(e,t)=>{let n=e?.constructor;return n&&n!==Object.prototype.constructor&&n.name?`${n.name}(${t})`:t},s=e=>{try{return Reflect.ownKeys(e)}catch{return[`[ownKeys threw]`]}};function c(e,t=0){try{return l(e,t)}catch{return(typeof e==`object`&&e||typeof e==`function`)&&r.delete(e),`[inspection threw]`}}function l(e,n=0){if(typeof e==`string`)return JSON.stringify(e);if(typeof e==`number`||e==null||typeof e==`boolean`||typeof e==`symbol`)return String(e);if(typeof e==`bigint`)return String(e)+`n`;if(typeof e==`object`||typeof e==`function`){if(r.has(e))return Te;r.add(e);let l;if(I in e)l=c(xe(e),n);else if(Array.isArray(e))l=!i||e.length<=1?`[${e.map(e=>c(e,n)).join(`,`)}]`:`[\n${a(n+1)}${e.map(e=>c(e,n+1)).join(`,
`+a(n+1))}\n${a(n)}]`;else if(e instanceof Date)l=De(e);else if(!t?.ignoreToString&&g(e,`toString`)&&typeof e.toString==`function`&&e.toString!==Object.prototype.toString&&e.toString!==Array.prototype.toString){let t=Oe(e);l=e instanceof Error&&e.cause!==void 0?`${t} (cause: ${c(e.cause,n)})`:t}else if(Symbol.iterator in e)l=`${e.constructor.name}(${c(Array.from(e),n)})`;else{let t=s(e);if(!i||t.length<=1){let r=`{${t.map(t=>`${Ee(t)}:${c(ke(e,t),n)}`).join(`,`)}}`;l=o(e,r)}else{let r=`{\n${t.map(t=>`${a(n+1)}${Ee(t)}: ${c(ke(e,t),n+1)}`).join(`,
`)}\n${a(n)}}`;l=o(e,r)}}return r.delete(e),l}return String(e)}return c(e,0)}var Te=`[Circular]`;function Ee(e){return typeof e==`string`?JSON.stringify(e):String(e)}function De(e){try{return e.toISOString()}catch{return`Invalid Date`}}function Oe(e){try{let t=e.toString();return typeof t==`string`?t:String(t)}catch{return`[toString threw]`}}function ke(e,t){try{return e[t]}catch{return`[property access threw]`}}var Ae=Symbol.for(`nodejs.util.inspect.custom`),je=e=>{try{return e=be(e),g(e,`toJSON`)&&ee(e.toJSON)&&e.toJSON.length===0?e.toJSON():Array.isArray(e)?e.map(je):e}catch{return`[toJSON threw]`}},Me=(()=>{let e=Object.getOwnPropertyDescriptor(Error,`stackTraceLimit`);return e===void 0?Object.isExtensible(Error):Object.hasOwn(e,`writable`)?e.writable===!0:e.set!==void 0})(),Ne=()=>Error.stackTraceLimit,Pe=e=>{Me&&(Error.stackTraceLimit=e)},Fe=class{constructor(e){this.value=e,this.done=!1}next(e){return this.done?(this.value=e,this):(this.done=!0,{value:this.value,done:!1})}},Ie=(()=>{let e=`~effect/Utils/internal`,t={[e]:e=>e()},n={[e]:e=>{try{return e()}finally{}}},r=Ne();if(r===0)return n[e];Pe(2);let i=t[e](()=>Error());return Pe(r),i.stack?.includes(e)===!0?t[e]:n[e]})();function Le(e,t,n){t===`__proto__`?Object.defineProperty(e,t,{value:n,writable:!0,enumerable:!0,configurable:!0}):e[t]=n}function Re(e,t){if(!Object.hasOwn(t,`__proto__`))Object.assign(e,t);else for(let n of Reflect.ownKeys(t))Object.prototype.propertyIsEnumerable.call(t,n)&&Le(e,n,t[n])}var R=`~effect/Effect`,ze=`~effect/Exit`,Be={_A:n,_E:n,_R:n},Ve=`${R}/identifier`,z=`${R}/args`,B=`${R}/evaluate`,V=`${R}/successCont`,H=`${R}/failureCont`,He=`${R}/ensureCont`,Ue=Symbol.for(`effect/Effect/Yield`),We={pipe(){return e(this,arguments)},toJSON(){return{...this}},toString(){return L(this.toJSON(),{ignoreToString:!0,space:2})},[Ae](){return this.toJSON()}},Ge={[R]:Be,...We,[Symbol.iterator](){return new Fe(this)},toJSON(){return{_id:`Effect`,op:this[Ve],...`~effect/Effect/args`in this?{args:this[z]}:void 0}}},Ke=e=>g(e,ze),qe=`~effect/Cause`,Je=`~effect/Cause/Reason`,Ye=e=>g(e,qe),U=class{constructor(e){this[qe]=qe,this.reasons=e}pipe(){return e(this,arguments)}toJSON(){return{_id:`Cause`,reasons:this.reasons.map(e=>e.toJSON())}}toString(){return`Cause(${L(this.reasons)})`}[Ae](){return this.toJSON()}[T](e){return Ye(e)&&this.reasons.length===e.reasons.length&&this.reasons.every((t,n)=>E(t,e.reasons[n]))}[_](){return S(this.reasons)}},Xe=new WeakMap,Ze=class{[Je];annotations;_tag;constructor(e,t,n){if(this[Je]=Je,this._tag=e,t!==Qe&&typeof n==`object`&&n&&t.size>0){let e=Xe.get(n);e&&(t=new Map([...e,...t])),Xe.set(n,t)}this.annotations=t}annotate(e,t){if(e.mapUnsafe.size===0)return this;let n=new Map(this.annotations);if(e.mapUnsafe.forEach((e,r)=>{t?.overwrite!==!0&&n.has(r)||n.set(r,e)}),t?.overwrite!==!0&&n.size===this.annotations.size)return this;let r=Object.assign(Object.create(Object.getPrototypeOf(this)),this);return r.annotations=n,r}pipe(){return e(this,arguments)}toString(){return L(this)}[Ae](){return this.toString()}},Qe=new Map,$e=class extends Ze{constructor(e,t=Qe){super(`Fail`,t,e),this.error=e}toString(){return`Fail(${L(this.error)})`}toJSON(){return{_tag:`Fail`,error:this.error}}[T](e){return ot(e)&&E(this.error,e.error)&&E(this.annotations,e.annotations)}[_](){return y(x(this._tag))(y(v(this.error))(v(this.annotations)))}},et=e=>new U(e),tt=(e,t)=>{let n=e.reasons.slice();for(let e of t.reasons)ct(e)&&!n.some(t=>ct(t)&&t.fiberId===e.fiberId&&t.annotations===e.annotations)&&n.push(e);return n.length===e.reasons.length?e:new U(n)},nt=e=>new U([new $e(e)]),rt=class extends Ze{constructor(e,t=Qe){super(`Die`,t,e),this.defect=e}toString(){return`Die(${L(this.defect)})`}toJSON(){return{_tag:`Die`,defect:this.defect}}[T](e){return st(e)&&E(this.defect,e.defect)&&E(this.annotations,e.annotations)}[_](){return y(x(this._tag))(y(v(this.defect))(v(this.annotations)))}},it=e=>new U([new rt(e)]),at=t(e=>Ye(e[0]),(e,t,n)=>t.mapUnsafe.size===0?e:new U(e.reasons.map(e=>e.annotate(t,n)))),ot=e=>e._tag===`Fail`,st=e=>e._tag===`Die`,ct=e=>e._tag===`Interrupt`;function lt(e){return ht(`Effect.evaluate: Not implemented`)}var W=e=>({...Ge,[Ve]:e.op,[B]:e[`~effect/Effect/evaluate`]??lt,[V]:e[V],[H]:e[H],[He]:e[He]}),ut=e=>{let t=W(e),n=function(e){this[z]=e};return n.prototype=t,function(e){return new n(e)}},dt=e=>{let t={[ze]:ze,_tag:e.op,get[e.prop](){return this[z]},...W(e),toString(){return`${e.op}(${L(this[z])})`},toJSON(){return{_id:`Exit`,_tag:e.op,[e.prop]:this[z]}},[T](e){return Ke(e)&&e._tag===this._tag&&E(this[`~effect/Effect/args`],e[`~effect/Effect/args`])},[_](){return y(x(e.op),v(this[z]))}},n=function(e){this[z]=e};return n.prototype=t,function(e){return new n(e)}},G=dt({op:`Success`,prop:`value`,[B](e){let t=e.getCont(V);return t?t[V](this[z],e,this):e.yieldWith(this)}}),ft={key:`effect/Cause/StackTrace`},pt=dt({op:`Failure`,prop:`cause`,[B](e){let t=this[z],n=!1;e.cache.stackFrame&&(t=at(t,{mapUnsafe:new Map([[ft.key,e.cache.stackFrame]])}),n=!0);let r=e.getCont(H),i=e._interruptedCause;if(i&&e.interruptible){let a=!1;for(;r&&e.interruptible;)a||=Ve in r,r=e.getCont(H);a&&(t=et(t.reasons.filter(e=>e._tag!==`Fail`))),t=tt(t,i),n=!0}return r?r[H](t,e,n?void 0:this):e.yieldWith(n?pt(t):this)}}),mt=e=>pt(nt(e)),ht=e=>pt(it(e)),gt=ut({op:`WithFiber`,[B](e){return this[z](e)}}),_t=function(){class e extends globalThis.Error{}let t=W({op:`YieldableError`,[B](){return mt(this)}});return delete t.toString,Object.assign(e.prototype,t),e}(),vt=function(){let e=Symbol.for(`effect/Data/Error/plainArgs`);return class extends _t{constructor(t){super(t?.message,t?.cause?{cause:t.cause}:void 0),t&&(Re(this,t),Object.defineProperty(this,e,{value:t,enumerable:!1}))}toJSON(){return{...this[e],...this}}}}(),yt=e=>{class t extends vt{_tag=e}return t.prototype.name=e,t},bt=`~effect/Cause/Done`,xt=e=>g(e,bt),St=e=>W({op:e.label,[B]:e.evaluate}),Ct=`~effect/Option`,wt={[Ct]:{_A:e=>e},...We,[Symbol.iterator](){return new Fe(this)}},Tt=Object.defineProperty(Object.assign(Object.create(wt),{_tag:`Some`,_op:`Some`,[T](e){return Ot(e)&&At(e)&&E(this.value,e.value)},[_](){return y(v(this._tag))(v(this.value))},toString(){return`some(${L(this.value)})`},toJSON(){return{_id:`Option`,_tag:this._tag,value:je(this.value)}}}),"valueOrUndefined",{get(){return this.value}}),Et=v(`None`),Dt=Object.assign(Object.create(wt),{_tag:`None`,_op:`None`,valueOrUndefined:void 0,[T](e){return Ot(e)&&kt(e)},[_](){return Et},toString(){return`none()`},toJSON(){return{_id:`Option`,_tag:this._tag}}}),Ot=e=>g(e,Ct),kt=e=>e._tag===`None`,At=e=>e._tag===`Some`,jt=Object.create(Dt),Mt=function(e){this.value=e};Mt.prototype=Tt;var Nt=e=>new Mt(e),Pt=`~effect/Result`,Ft={[Pt]:{_A:e=>e,_E:e=>e},...We,[Symbol.iterator](){return new Fe(this)}},It=Object.assign(Object.create(Ft),{_tag:`Success`,_op:`Success`,[T](e){return Rt(e)&&Bt(e)&&E(this.success,e.success)},[_](){return y(v(this._tag))(v(this.success))},toString(){return`success(${L(this.success)})`},toJSON(){return{_id:`Result`,_tag:this._tag,value:je(this.success)}}}),Lt=Object.assign(Object.create(Ft),{_tag:`Failure`,_op:`Failure`,[T](e){return Rt(e)&&zt(e)&&E(this.failure,e.failure)},[_](){return y(v(this._tag))(v(this.failure))},toString(){return`failure(${L(this.failure)})`},toJSON(){return{_id:`Result`,_tag:this._tag,failure:je(this.failure)}}}),Rt=e=>g(e,Pt),zt=e=>e._tag===`Failure`,Bt=e=>e._tag===`Success`,Vt=function(e){this.failure=e};Vt.prototype=Lt;var Ht=e=>new Vt(e),Ut=function(e){this.success=e};Ut.prototype=It;var Wt=e=>new Ut(e),Gt=()=>jt,Kt=Nt,qt=kt,Jt=t(2,(e,t)=>qt(e)?t():e.value)(a),Yt=`~effect/Context/Service`,Xt=function(){function e(){}let t=e;Object.setPrototypeOf(t,Zt);let n=(e,n)=>(t.key=e,n?.defaultValue&&(t[$t]=$t,t.defaultValue=n.defaultValue),n?.make&&(t.make=n.make),n?.fiberCached&&Qt.add(e),t);return arguments.length>0?n(arguments[0],arguments[1]):n},Zt={[Yt]:Yt,...St({label:`Service`,evaluate(e){return G(K(e.context,this))}}),toJSON(){return{_id:`Service`,key:this.key}},of(e){return e},context(e){return hn(this,e)},use(e){return gt(t=>e(K(t.context,this)))},useSync(e){return gt(t=>G(e(K(t.context,this))))}},Qt=new Set,$t=`~effect/Context/Reference`,en=`~effect/Context`,tn=8,nn=(e,t,n,r,i)=>{let a=Object.create(ln);return a.cacheRoot=e??a,a.base=t,a.overlay=n,a.depth=r,a._flat=void 0,a.baseHits=0,a.maxDepth=i,a},rn=(e,t)=>{t&&(rn(e,t.parent),e.set(t.key,t.value))},an=e=>{if(e._flat)return e._flat;if(!e.overlay)return e._flat=e.base;let t=new Map(e.base);return rn(t,e.overlay),e._flat=t},on=Symbol(),sn=(e,t)=>{let n=e;for(let e=n.overlay;e;e=e.parent)if(e.key===t)return e.value;let r=n.base.get(t);return r===void 0&&!n.base.has(t)?on:(n.overlay&&++n.baseHits>=n.base.size&&n.baseHits>=tn&&(n.base=an(n),n.overlay=void 0,n.depth=0),r)},cn=(e,t)=>{let n=t?.maxDepth;return nn(void 0,e,void 0,0,Number.isInteger(n)&&n>=0?n:8)},ln={get mapUnsafe(){return an(this)},...We,[en]:{_Services:e=>e},toJSON(){return{_id:`Context`,services:Array.from(this.mapUnsafe).map(([e,t])=>({key:e,value:t}))}},[T](e){if(!dn(e))return!1;let t=this.mapUnsafe,n=e.mapUnsafe;if(t.size!==n.size)return!1;for(let[e,r]of t)if(!n.has(e)||!E(r,n.get(e)))return!1;return!0},[_](){return oe(this.mapUnsafe.size)}},un=(e,t)=>e.cacheRoot===t.cacheRoot,dn=e=>g(e,en),fn=e=>!!e[$t],pn=()=>mn,mn=cn(new Map),hn=(e,t)=>cn(new Map([[e.key,t]])),gn=t(3,(e,t,n)=>_n(e,t.key,n)),_n=(e,t,n)=>{let r=e,i=Qt.has(t)?void 0:r.cacheRoot;if(r.depth>=r.maxDepth){let e=new Map(r._flat??r.base);return r._flat||rn(e,r.overlay),e.set(t,n),nn(i,e,void 0,0,r.maxDepth)}return nn(i,r.base,{key:t,value:n,parent:r.overlay},r.depth+1,r.maxDepth)},vn=(e,t)=>{let n=sn(e,t);return n===on?void 0:n},K=t(2,(e,t)=>{let n=sn(e,t.key);if(n===on){if(fn(t))return bn(t);throw xn(t)}return n}),yn=`~effect/Context/defaultValue`,bn=e=>yn in e?e[yn]:e[yn]=e.defaultValue(),xn=e=>{let t=Error(`Service not found${e.key?`: ${String(e.key)}`:``}`);if(t.stack){let e=t.stack.split(`
`);e.splice(1,3),t.stack=e.join(`
`)}return t},q=Xt,Sn=Wt,Cn=Ht,wn=zt,Tn=q(`effect/Scheduler`,{fiberCached:!0,defaultValue:()=>new An}),En=e=>{let t=!1;return Promise.resolve().then(()=>{t||e()}),()=>{t=!0}},Dn=`setImmediate`in globalThis?e=>{let t=globalThis.setImmediate(e);return()=>globalThis.clearImmediate(t)}:e=>{let t=setTimeout(e,0);return()=>clearTimeout(t)},On=e=>{try{return Dn(e)}catch{return En(e)}},kn=class{buckets=[];scheduleTask(e,t){let n=this.buckets,r=n.length,i,a=0;for(;a<r&&!(n[a][0]>t);a++)i=n[a];i&&i[0]===t?i[1].push(e):a===r?n.push([t,[e]]):n.splice(a,0,[t,[e]])}drain(){let e=this.buckets;return this.buckets=[],e}},An=class{executionMode;setImmediate;constructor(e=`async`,t){this.executionMode=e,this.setImmediate=t??(e===`sync`?En:On)}shouldYield(e){return e.currentOpCount>=e.cache.maxOpsBeforeYield}makeDispatcher(){return new jn(this.setImmediate)}},jn=class{tasks=new kn;running=void 0;setImmediate;constructor(e=On){this.setImmediate=e}scheduleTask(e,t){this.tasks.scheduleTask(e,t),this.running===void 0&&(this.running=this.setImmediate(this.afterScheduled))}afterScheduled=()=>{this.running=void 0,this.runTasks()};runTasks(){let e=this.tasks.drain();for(let t=0;t<e.length;t++){let n=e[t][1];for(let e=0;e<n.length;e++)n[e]()}}flush(){for(;this.tasks.buckets.length>0;)this.running!==void 0&&(this.running(),this.running=void 0),this.runTasks()}},Mn=q(`effect/Scheduler/MaxOpsBeforeYield`,{fiberCached:!0,defaultValue:()=>2048}),Nn=q(`effect/Scheduler/PreventSchedulerYield`,{fiberCached:!0,defaultValue:()=>!1}),Pn=`effect/Tracer/ParentSpan`,Fn=`effect/Tracer`,In=`effect/Metric/FiberRuntimeMetrics`,Ln=q(`effect/References/CurrentStackFrame`,{fiberCached:!0,defaultValue:o}),Rn=q(`effect/References/TracerEnabled`,{fiberCached:!0,defaultValue:i}),zn=q(`effect/References/CurrentLogLevel`,{fiberCached:!0,defaultValue:()=>`Info`}),Bn=q(`effect/References/MinimumLogLevel`,{fiberCached:!0,defaultValue:()=>`Info`}),Vn=class extends Ze{constructor(e,t=Qe){super(`Interrupt`,t,`Interrupted`),this.fiberId=e}toString(){return`Interrupt(${this.fiberId})`}toJSON(){return{_tag:`Interrupt`,fiberId:this.fiberId}}[T](e){return ct(e)&&this.fiberId===e.fiberId&&this.annotations===e.annotations}[_](){return x(`${this._tag}:${this.fiberId}`)}},Hn=e=>new U([new Vn(e)]),Un=e=>e.reasons.some(ot),Wn=e=>{for(let t=0;t<e.reasons.length;t++){let n=e.reasons[t];if(n._tag===`Fail`)return Sn(n.error)}return Cn(e)},Gn=e=>e.reasons.some(st),Kn=e=>Gn(e)&&Un(e)?et(e.reasons.map(e=>e._tag===`Fail`&&!xt(e.error)?new rt(e.error,e.annotations):e)):e,qn=e=>Gn(e)?Cn(Kn(e)):Wn(e),Jn=e=>{let t;for(let n of e.reasons){if(n._tag===`Fail`)return n.error;n._tag===`Die`&&(t??=n)}return t===void 0?e.reasons.length>0?new globalThis.Error(`All fibers interrupted without error`):new globalThis.Error(`Empty cause`):t.defect},Yn=`~effect/Fiber`,Xn={_A:n,_E:n},Zn={id:0},Qn=(()=>{try{return globalThis.process?.getBuiltinModule?.(`node:async_hooks`)?.AsyncResource}catch{return}})(),$n=()=>Qn===void 0?void 0:new Qn(`effect/Fiber`),er=class{constructor(e,t=!0){this.setContext(e),this.id=++Zn.id,this.currentOpCount=0,this.interruptible=t,this._stack=[],this._observers=void 0,this._exit=void 0,this._children=void 0,this._interruptedCause=void 0,this._yielded=void 0,this._autoYielded=!1,this._running=!1,this._deferredInterrupt=!1,this._parent=void 0,this._asyncContext=void 0,this.cache.runtimeMetrics?.recordFiberStart(this.context)}get[Yn](){return Xn}get currentDispatcher(){return this._dispatcher??=this.cache.scheduler.makeDispatcher()}getRef(e){return K(this.context,e)}addObserver(e){return this._exit?(e(this._exit),s):(this._observers===void 0?this._observers=[e]:this._observers.push(e),()=>this.removeObserver(e))}removeObserver(e){if(this._exit||this._observers===void 0)return;let t=this._observers.indexOf(e);t>=0&&this._observers.splice(t,1)}interruptUnsafe(e,t){if(this._exit)return;let n=Hn(e);this.cache.stackFrame&&(n=at(n,hn(ft,this.cache.stackFrame))),t&&(n=at(n,t)),this._interruptedCause=this._interruptedCause?tt(this._interruptedCause,n):n,this.interruptible&&(this._running?this._deferredInterrupt=!0:this.evaluate(J(this._interruptedCause)))}pollUnsafe(){return this._exit}evaluate(e){if(this._exit)return;if(this._asyncContext!==void 0){let t=this._asyncContext;this._asyncContext=void 0;try{return t.runInAsyncScope(this.evaluate,this,e)}finally{t.emitDestroy()}}else if(this._yielded!==void 0){let e=this._yielded;this._yielded=void 0,e()}let t=this.runLoop(e);if(t===Ue){this._asyncContext=$n();return}let n=ir.interruptChildren&&ir.interruptChildren(this);if(n!==void 0)return this.evaluate(mr(n,()=>t));if(this._exit=t,this.cache.runtimeMetrics?.recordFiberEnd(this.context,this._exit),this._parent&&=(this._parent._children?.delete(this),void 0),this._observers!==void 0){let e=this._observers;this._observers=void 0;for(let n=0;n<e.length;n++)e[n](t)}this._stack.length=0,this._children=void 0,this.context=pn();let r=this.cache;(r.span!==void 0||r.stackFrame!==void 0)&&(this.cache={...r,span:void 0,stackFrame:void 0})}runLoop(e){let t=globalThis[Se];globalThis[Se]=this;let n=this._running;this._running=!0;let r=!1,i=this._autoYielded;this._autoYielded=!1;let a=e;this.currentOpCount=+!!i;try{for(;;)try{this._deferredInterrupt&&(this._deferredInterrupt=!1,a=J(this._interruptedCause)),this.currentOpCount++;let e=this.cache;if(!i&&!r&&!e.preventYield&&e.scheduler.shouldYield(this)?(r=!0,a=this.yieldNow(a,0,!0)):(i=!1,a=e.tracerContext?e.tracerContext(a,this):a[B](this)),a===Ue){let e=this._yielded;if(`~effect/Exit`in e)return this._deferredInterrupt=!1,this._yielded=void 0,e;if(this._deferredInterrupt){this._yielded=void 0,e();continue}return Ue}}catch(e){if(!g(a,`~effect/Effect/evaluate`))return ht(`Fiber.runLoop: Not a valid effect: ${String(a)}`);a=ht(e)}}finally{this._running=n,globalThis[Se]=t}}getCont(e){if(this._deferredInterrupt)return this._deferredInterrupt=!1,nr;for(;;){let t=this._stack.pop();if(!t)return;let n=t[He];if(n!==void 0){let r=n.call(t,this);if(r)return r[e]=r,r}if(t[e])return t}}succeedWith(e){if(!(++this.currentOpCount&rr-1))return G(e);let t=this.getCont(V);return t?t[V](e,this):this.yieldWith(G(e))}yieldWith(e){return this._yielded=e,Ue}yieldNow(e,t=0,n=!1){let r=!1;return this.currentDispatcher.scheduleTask(()=>{r||(this._autoYielded=n,this.evaluate(e))},t),this.yieldWith(()=>{r=!0})}children(){return this._children??=new Set}pipe(){return e(this,arguments)}setContext(e){let t=this.context;if(this.context=e,t!==void 0&&un(t,e))return;let n=e.cacheRoot,r=n._fiberCache??=tr(e);this.cache?.scheduler!==r.scheduler&&(this._dispatcher=void 0),this.cache=r}get currentSpanLocal(){let e=this.cache.span;return e?._tag===`Span`?e:void 0}},tr=e=>{let t=vn(e,Fn);return{scheduler:K(e,Tn),tracer:t,tracerContext:t?t.context:void 0,tracerEnabled:K(e,Rn),span:vn(e,Pn),logLevel:K(e,zn),minimumLogLevel:K(e,Bn),stackFrame:K(e,Ln),runtimeMetrics:vn(e,In),maxOpsBeforeYield:K(e,Mn),preventYield:K(e,Nn)}},nr={[V](e,t){return J(t._interruptedCause)},[H](e,t){return J(t._interruptedCause)}},rr=32,ir={interruptChildren:void 0},ar=G,J=pt,or=mt,sr=ut({op:`Suspend`,[B](e){let t=this[z];return t()}}),cr=e=>{let t=typeof e==`function`?e:e.try,n=typeof e==`function`?e=>new Er(e,`An error occurred in Effect.try`):e.catch;return sr(()=>{try{return ar(t())}catch(e){return or(n(e))}})},lr=function(e){return e._stack.push(this),this[z]},ur=W({op:`OnSuccess`,[B]:lr}),dr=function(e,t,n){this[z]=e,this[V]=t,this.payload=n};dr.prototype=ur;var fr=(()=>{let e=Ne();if(e===0)return!1;let t=`~effect/Effect/stackProbe`,n={[t]:function(){return Error()}};Pe(1);let r=n[t]();return Pe(e),r.stack?.includes(`[as `+t+`]`)===!0})(),pr=function(e){let t=this.payload;return t(e)},mr=t(2,(e,t)=>new dr(e,pr,t)),hr=e=>e[ze]!==void 0,gr=e=>yr(e,{onFailure:Gt,onSuccess:Kt}),_r=function(e,t){let n=this.payload;return t.succeedWith(fr?n.onSuccess(e):Ie(()=>n.onSuccess(e)))},vr=((e,t)=>{let n=W({op:e,[B]:lr,[V]:_r,[H]:t}),r=function(e,t){this[z]=e,this.payload=t};return r.prototype=n,r})(`Match`,function(e,t){let n=qn(e);if(wn(n))return J(n.failure);let r=this.payload;return t.succeedWith(fr?r.onFailure(n.success):Ie(()=>r.onFailure(n.success)))}),yr=t(2,(e,t)=>new vr(e,t)),br=e=>(t,n)=>{let r=new er(n?.scheduler?gn(e,Tn,n.scheduler):e,n?.uninterruptible!==!0);if(r.evaluate(t),r._exit)return r;if(n?.signal){if(n.signal.aborted)r.interruptUnsafe();else{let e=()=>r.interruptUnsafe();n.signal.addEventListener(`abort`,e,{once:!0}),r.addObserver(()=>n.signal.removeEventListener(`abort`,e))}}return n?.onFiberStart&&n.onFiberStart(r),r},xr=e=>{let t=br(e);return e=>{if(hr(e))return e;let n=new An(`sync`),r=t(e,{scheduler:n});return r._dispatcher?.flush(),r._exit??ht(new wr(r))}},Sr=(e=>{let t=xr(e);return e=>{let n=t(e);if(n._tag===`Failure`)throw Jn(n.cause);return n.value}})(pn()),Cr=`~effect/Cause/AsyncFiberError`,wr=class extends yt(`AsyncFiberError`){[Cr]=Cr;constructor(e){super({message:`An asynchronous Effect was executed with Effect.runSync`,fiber:e})}},Tr=`~effect/Cause/UnknownError`,Er=class extends yt(`UnknownError`){[Tr]=Tr;constructor(e,t){super({message:t,cause:e})}},Y={bold:`1`,red:`31`,green:`32`,yellow:`33`,blue:`34`,cyan:`36`,white:`37`,gray:`90`,black:`30`,bgBrightRed:`101`};Y.gray,Y.blue,Y.green,Y.yellow,Y.red,Y.bgBrightRed,Y.black;var Dr=cr,Or=gr,kr=Sr,Ar=`uniform sampler2D uScene;
uniform vec4 uSource; // Tile origin and inverse size in framebuffer pixels.
uniform vec4 uGlass; // Button center and half extents in framebuffer pixels.
uniform float uPixelRatio;
uniform float uRadius;
uniform float uOpacity;
out vec4 outColor;

vec3 sceneColor(vec2 point) {
  return texture(uScene, (point - uSource.xy) * uSource.zw).rgb;
}

vec3 linearLight(vec2 point) {
  vec3 light = sceneColor(point);
  return light * light;
}

vec3 diffuseLight(vec2 point, vec2 radius) {
  // Blur in linear light so bright pigment bleeds softly into darker glass.
  vec2 x = vec2(radius.x, 0);
  vec2 y = vec2(0, radius.y);
  vec2 a = 0.72 * (x + y);
  vec2 b = 0.72 * (x - y);
  return 0.24 * linearLight(point)
    + 0.11 * (linearLight(point + x) + linearLight(point - x)
            + linearLight(point + y) + linearLight(point - y))
    + 0.08 * (linearLight(point + a) + linearLight(point - a)
            + linearLight(point + b) + linearLight(point - b));
}

void main() {
  vec2 point = gl_FragCoord.xy;
  vec2 local = (point - uGlass.xy) / uPixelRatio;
  vec2 halfSize = uGlass.zw / uPixelRatio;
  vec2 corner = abs(local) - (halfSize - uRadius);
  vec2 outside = max(corner, 0.0);
  float distance = length(outside) + min(max(corner.x, corner.y), 0.0) - uRadius;
  float coverage = 1.0 - smoothstep(-0.55, 0.55, distance);
  vec3 original = sceneColor(point);
  if (coverage <= 0.0) {
    outColor = vec4(original, 1);
    return;
  }

  vec2 axis = corner.x > corner.y ? vec2(1, 0) : vec2(0, 1);
  vec2 normal = (dot(outside, outside) > 0.0 ? normalize(outside) : axis) * sign(local);
  float depth = max(0.0, -distance);
  // A shallow dome across the face magnifies the wash. The curved bevel
  // pulls it farther toward the edge, then fades before the opposing rim.
  vec2 face = local / halfSize;
  float dome = 0.45 + 0.55 * min(1.0, dot(face, face));
  float bevel = exp(-depth / 6.0) * (1.0 - smoothstep(8.0, 17.0, depth));
  vec2 curve = vec2(9.0, 4.0) * face * dome;
  vec2 ray = point - uPixelRatio * (curve + 12.5 * bevel * normal);
  vec2 spread = uPixelRatio * (0.65 * face * dome + 3.15 * bevel * normal);
  vec2 frost = mix(vec2(5.0, 4.0), vec2(3.0, 2.5), bevel) * uPixelRatio;
  // The curvature offsets each wavelength before scattering it.
  vec3 diffused = vec3(
    diffuseLight(ray + spread, frost).r,
    diffuseLight(ray, frost).g,
    diffuseLight(ray - spread, frost).b
  );
  vec3 direct = vec3(
    linearLight(ray + spread).r,
    linearLight(ray).g,
    linearLight(ray - spread).b
  );
  vec3 transmitted = sqrt(mix(direct, diffused, 0.74));
  float neutral = min(min(transmitted.r, transmitted.g), transmitted.b);
  vec3 chroma = transmitted - neutral;
  float color = smoothstep(0.055, 0.44, max(max(chroma.r, chroma.g), chroma.b));
  vec3 smoke = vec3(0.057, 0.047, 0.071);
  vec3 glass = smoke + transmitted * vec3(0.453, 0.439, 0.505) + chroma * (0.43 * color);
  float light = max(0.0, dot(normal, vec2(-0.41, 0.91)));
  float lip = exp(-square((depth - 0.88) / 0.84));
  float shoulder = exp(-square((depth - 2.5) / 2.6));
  glass += vec3(0.63, 0.56, 0.73) * (lip * (0.014 + 0.078 * light) + 0.019 * shoulder);
  glass += vec3(0.019, 0.016, 0.026) * smoothstep(-halfSize.y, halfSize.y, local.y);
  // Limit bright backgrounds beneath the white label without shifting hue.
  float luminance = dot(pow(glass, vec3(2.2)), vec3(0.2126, 0.7152, 0.0722));
  glass *= min(1.0, pow(0.15 / max(luminance, 0.001), 1.0 / 2.2));
  outColor = vec4(mix(original, glass, coverage * uOpacity), 1);
}
`;function jr(e,t,n,r){let i=e.createTexture();if(!i)throw Error(`Cannot allocate download glass`);let a=r.uniform(`uSource`),o=r.uniform(`uGlass`),s=r.uniform(`uPixelRatio`),c=r.uniform(`uRadius`),l=r.uniform(`uOpacity`),u=1;e.uniform1i(r.uniform(`uScene`),2);function d(){e.activeTexture(e.TEXTURE0+2),e.bindTexture(e.TEXTURE_2D,i)}d(),e.texParameteri(e.TEXTURE_2D,e.TEXTURE_MIN_FILTER,e.LINEAR),e.texParameteri(e.TEXTURE_2D,e.TEXTURE_MAG_FILTER,e.LINEAR),e.texParameteri(e.TEXTURE_2D,e.TEXTURE_WRAP_S,e.CLAMP_TO_EDGE),e.texParameteri(e.TEXTURE_2D,e.TEXTURE_WRAP_T,e.CLAMP_TO_EDGE);let f=0,p=0,m;function h(){let r=t.getBoundingClientRect(),i=n.getBoundingClientRect();if(!r.width||!r.height||!i.width||!i.height){m=void 0,delete n.dataset.glass;return}let a=t.width/r.width,o=t.height/r.height,s={x:(i.left-r.left)*a,y:(r.bottom-i.bottom)*o,width:i.width*a,height:i.height*o};function c(e){let n=Math.max(0,Math.floor(s.x-e)),r=Math.max(0,Math.floor(s.y-e)),i=Math.min(t.width,Math.ceil(s.x+s.width+e)),a=Math.min(t.height,Math.ceil(s.y+s.height+e));return{x:n,y:r,width:i-n,height:a-r}}let l=c(1);if(l.width<=0||l.height<=0){m=void 0,delete n.dataset.glass;return}let u=c(32*a);(u.width!==f||u.height!==p)&&(d(),e.texImage2D(e.TEXTURE_2D,0,e.RGB8,u.width,u.height,0,e.RGB,e.UNSIGNED_BYTE,null),f=u.width,p=u.height),m={glass:s,scissor:l,tile:u,ratio:a,radius:Number.parseFloat(getComputedStyle(n).borderTopLeftRadius)},n.dataset.glass=`live`}function ee(e){let t=m,n=u;return u=e,u>0&&h(),n!==u||t?.glass.x!==m?.glass.x||t?.glass.y!==m?.glass.y||t?.glass.width!==m?.glass.width||t?.glass.height!==m?.glass.height}function te(){if(!m||u<=0)return;let{glass:t,scissor:n,tile:i,ratio:f,radius:p}=m;d(),e.copyTexSubImage2D(e.TEXTURE_2D,0,0,0,i.x,i.y,i.width,i.height),e.useProgram(r.program),e.uniform4f(a,i.x,i.y,1/i.width,1/i.height),e.uniform4f(o,t.x+t.width/2,t.y+t.height/2,t.width/2,t.height/2),e.uniform1f(s,f),e.uniform1f(c,p),e.uniform1f(l,u),e.enable(e.SCISSOR_TEST),e.scissor(n.x,n.y,n.width,n.height),e.drawArrays(e.TRIANGLES,0,3),e.disable(e.SCISSOR_TEST)}function g(){delete n.dataset.glass,e.deleteTexture(i)}return{resize:h,align:ee,draw:te,release:g}}var Mr=`float openingSweep(float x, float time) {
  float age = max(0.0, time);
  float head = 0.17 + 0.39 * age;
  return exp(-square((x - head) / 0.20) - 0.19 * age);
}

// The whole projected sheet rolls over one broad fold. The pigment,
// the pointer and the optical layer all follow the same projection.
float curtainTurn(float x, float time) {
  return 15.8 * x - 1.95 * time + 0.69 * sin(6.4 * x - 0.58 * time);
}

// Preserve the lower bank of the wash above the horizon as the folds turn.
float curtainHeight(float y) {
  float lift = 0.15 * smoothstep(0.0, 0.32, y);
  return lift + y * (0.38 + 0.47 * y);
}

// Map the projected curtain back to the pigment sheet. Higher folds lean
// farther than their hems. Both the display and pointer use this mapping.
vec2 curtainPaper(vec2 view, float time) {
  // Keep the projection through the original curtain, then fit the
  // upper sky onto the sheet with room for a rising wisp at the top.
  const float shoulder = 0.68;
  float upper = max(0.0, view.y - shoulder);
  float height = min(view.y, shoulder) + upper / (1.0 + 6.5 * upper);
  view.y = curtainHeight(height / 0.84);
  float x = view.x;
  float altitude = view.y - curtainHem(x);
  float rise = smoothstep(-0.035, 0.36, altitude);
  float phase = curtainTurn(x, time);
  float ripple = 28.0 * x - 2.82 * time + 2.6 * altitude;
  // Raise two broad folds at different heights. The center stays low,
  // and the higher pigment stretches farther across the folds.
  float wings = 0.136 * exp(-square((x - 0.18) / 0.18))
    + 0.119 * exp(-square((x - 0.77) / 0.16));
  float turningFold = sin(phase + 0.8 + 1.08 * rise);
  float lift = wings + (0.049 + 0.070 * rise) * turningFold
    + (0.010 + 0.011 * rise) * sin(ripple)
    + (0.024 + 0.095 * rise) * openingSweep(x, time);
  float lean = (0.020 + 0.058 * rise) * cos(phase + 0.8 + 1.08 * rise)
    + 0.010 * cos(ripple) + 0.027 * sin(0.41 * time) - 0.043 * rise;
  float widthFade = smoothstep(0.0, 0.13, x) * (1.0 - smoothstep(0.87, 1.0, x));
  float heightFade = smoothstep(0.006, 0.12, view.y) * (1.0 - smoothstep(0.65, 0.94, view.y));
  return view - heightFade * vec2(lean * widthFade, lift);
}
`,Nr=`uniform sampler2D uWet;
uniform sampler2D uStain; // Settled pigment and drying-edge deposits.
uniform vec2 uGrid;
uniform float uTime;
uniform float uRate;
uniform bool uSeed;
uniform int uDropCount;
uniform int uAmbientCount;
uniform vec4 uDrops[12];
uniform vec4 uInks[12];
uniform vec2 uRise[12]; // Material age and normalized lift of pointer wisps.

layout(location = 0) out vec4 nextWet;
layout(location = 1) out vec4 nextStain;

vec3 bleed(vec4 from, vec4 to) {
  float damp = smoothstep(0.012, 0.23, max(from.a, to.a));
  return (from.rgb - to.rgb) * damp;
}

vec2 wispFootprint(vec2 delta, vec2 origin, float tilt, float radius, float progress) {
  // The head climbs from the contact point. A narrower, gently curved
  // tip and a softer skirt leave a veil in the same pigment buffers.
  float reach = clamp(0.87 - origin.y, 0.08, 0.28);
  float height = mix(0.052, reach, smoothstep(0.0, 1.0, progress));
  if (delta.y <= -0.020 || delta.y >= height) return vec2(0);
  float up = max(0.0, delta.y);
  float altitude = up / height;
  float base = origin.y - curtainHem(origin.x);
  float lean = rayLean(origin.x, base + up, uTime) - rayLean(origin.x, base, uTime);
  float curl = 2.0 * lean + 0.12 * up * tilt;
  float width = radius * mix(1.06, 0.29, smoothstep(0.14, 1.0, altitude));
  float distance = (delta.x - curl) / width;
  float envelope = smoothstep(-0.020, 0.016, delta.y) * (1.0 - smoothstep(0.62, 1.0, altitude));
  envelope *= 0.52 + 0.48 * exp(-3.0 * square(altitude - 0.31));
  float core = exp(-1.8 * square(distance));
  float skirt = exp(-0.55 * square(distance));
  return vec2(envelope * (0.61 * core + 0.39 * skirt), envelope * skirt);
}

void main() {
  vec2 cell = 1.0 / uGrid;
  vec2 uv = gl_FragCoord.xy * cell;
  vec2 paper = uv * vec2(2, 1);
  vec4 foundation = openingWash(uv);
  // Preserve the reference material's flow and diffusion in paper units
  // as the simulation grid gets finer.
  float gridScale = uGrid.y / 128.0;
  float diffusionRate = uRate * square(gridScale);
  if (uSeed) {
    nextWet = vec4(foundation.rgb * 0.14, dot(foundation.rgb, vec3(0.54)));
    nextStain = vec4(foundation.rgb * 0.86, foundation.a);
    return;
  }

  vec4 wet = texture(uWet, uv);
  vec4 stain = texture(uStain, uv);
  vec4 west = texture(uWet, uv - vec2(cell.x, 0));
  vec4 east = texture(uWet, uv + vec2(cell.x, 0));
  vec4 south = texture(uWet, uv - vec2(0, cell.y));
  vec4 north = texture(uWet, uv + vec2(0, cell.y));

  float fiber = paperTooth(paper);
  float sizing = noise(paper * vec2(18, 22));
  vec2 slope = gridScale * vec2(west.a - east.a, south.a - north.a);
  float gradient = length(slope);
  // A thinning, uneven front loses water quickly. Flow toward that
  // boundary takes pigment with it, where some of it is deposited.
  float dryingFront = smoothstep(0.008, 0.074, gradient) * smoothstep(0.012, 0.072, wet.a)
    * (1.0 - smoothstep(0.13, 0.42, wet.a));
  vec2 current = vec2(
    0.28 + 0.41 * sin(paper.y * 24.0 + paper.x * 3.0 - uTime * 0.9),
    0.33 * sin(paper.x * 12.0 - paper.y * 4.0 + uTime * 0.4)
  );
  vec2 flow = (current + (2.9 + 1.1 * sizing) * slope + (fiber - 0.5) * vec2(0.34, -0.46))
    * smoothstep(0.005, 0.30, wet.a);
  flow += 0.56 * dryingFront * slope / (0.022 + gradient);
  // Backtrace the local flow, then let neighboring damp cells exchange pigment.
  vec4 carried = texture(uWet, uv - uRate * gridScale * flow * cell);
  float water = carried.a + diffusionRate * 0.16 * (west.a + east.a + south.a + north.a - 4.0 * wet.a);
  vec3 pigment = max(vec3(0), carried.rgb + diffusionRate * (0.09 + fiber * 0.067) *
    (bleed(west, wet) + bleed(east, wet) + bleed(south, wet) + bleed(north, wet)));

  for (int i = 0; i < uDropCount; i++) {
    vec4 drop = uDrops[i];
    float radius = uInks[i].a;
    bool ambient = i < uAmbientCount;
    // Keep each rising plume attached to the point where it touched the
    // sheet. Its age advances in input time while the sheet drifts slowly.
    vec2 rise = uRise[i];
    vec2 origin = ambient ? drop.xy : curtainPaper(drop.xy, uTime - rise.x);
    vec2 delta = (uv - origin) * vec2(2, 1);
    vec2 coverage;
    if (ambient) {
      vec2 swept = vec2(delta.x, delta.y - drop.z * delta.x);
      float footprint = length(swept / (radius * vec2(1.46, 0.47)));
      float irregular = footprint + (fiber - 0.5) * 0.23;
      coverage = 1.0 - vec2(smoothstep(0.23, 1.0, irregular), smoothstep(0.50, 1.38, irregular));
    } else {
      coverage = wispFootprint(delta, origin, drop.z, radius, rise.y);
    }
    pigment += coverage.x * drop.w * uInks[i].rgb;
    water += coverage.y * drop.w * (ambient ? 1.94 : 1.58);
  }

  water = clamp(water * (1.0 - uRate * (0.041 - 0.022 * sizing)) - uRate * (0.0011 + 0.011 * dryingFront), 0.0, 1.0);
  // Fresh water lifts old color. Pigment settles fastest in the grain
  // and at the drying boundary of a puddle.
  float lift = smoothstep(0.25, 0.80, water) * uRate * 0.028;
  pigment += stain.rgb * lift;
  stain = mix(stain * (1.0 - lift), foundation, uRate * 0.005);
  float dry = 1.0 - smoothstep(0.045, 0.57, water);
  float settle = 0.005 + dry * 0.078 + dryingFront * 0.12;
  // Pigments collect in hollows to different degrees. Some color stays
  // suspended longer, so a mixed wash can separate as it dries.
  float hollow = smoothstep(0.26, 0.71, 1.0 - fiber);
  vec3 granulation = mix(vec3(0.50, 0.85, 0.69), vec3(1.51, 1.13, 1.31), hollow);
  vec3 deposited = pigment * uRate * settle * granulation;
  float edgePigment = dot(deposited, vec3(1)) * dryingFront;
  nextWet = vec4(pigment - deposited, water);
  nextStain = stain + vec4(deposited, edgePigment);
}
`,Pr=`float hash(vec2 p) {
  vec3 q = fract(vec3(p.xyx) * 0.1031);
  q += dot(q, q.yzx + 33.33);
  return fract((q.x + q.y) * q.z);
}

float noise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash(i), hash(i + vec2(1, 0)), f.x),
    mix(hash(i + vec2(0, 1)), hash(i + 1.0), f.x),
    f.y
  );
}

float square(float x) { return x * x; }

float curtainHem(float x) {
  return 0.146 + 0.193 * pow(abs(2.0 * x - 1.0), 1.7) + 0.025 * sin(13.0 * x + 0.2)
    + 0.087 * exp(-square((x - 0.145) / 0.097));
}

// Nearby rays share a direction, with a gentle turn at their top.
float rayLean(float x, float altitude, float time) {
  float y = max(0.0, altitude);
  float phase = 11.5 * x - 0.74 * time;
  return y * (0.049 + 0.12 * sin(phase)) + square(y) * 0.20 * sin(phase + 1.14);
}

vec3 ribbonColor(float x) {
  vec3 jade = mix(appJade[1], appJade[2], smoothstep(0.04, 0.22, x));
  vec3 violet = mix(appViolet[1], appViolet[2], smoothstep(0.45, 0.65, x));
  vec3 blue = mix(appBlue[1], appBlue[2], smoothstep(0.73, 0.97, x));
  vec3 color = mix(jade, violet, smoothstep(0.30, 0.56, x));
  return mix(color, blue, smoothstep(0.62, 0.80, x));
}

// Translate the UI swatches to relative pigment amounts. The solver can
// still mix the deposited pigments while the optical layer uses the swatches.
vec3 pigmentRecipe(vec3 color) {
  vec3 depth = -log(max(color, vec3(0.05)));
  float neutral = 0.66 * min(min(depth.r, depth.g), depth.b);
  vec3 ink = depth - neutral;
  return ink / dot(ink, vec3(1));
}

// Paper height is fixed in paper space. Fine pigment clumps use the
// smaller hollows at display resolution, independent of simulation cells.
float paperTooth(vec2 xy) {
  return 0.64 * noise(xy * vec2(53, 67)) + 0.36 * noise(xy * vec2(83, 91) + 13.0);
}

vec4 openingWash(vec2 uv) {
  vec2 paper = uv * vec2(2, 1);
  float x = uv.x;
  float cloud = noise(paper * vec2(8, 13));
  float fiber = noise(paper * vec2(35, 46));
  float feather = noise(paper * 83.0);
  float roughness = 0.031 * (cloud - 0.5) + 0.012 * (fiber - 0.5) + 0.003 * (feather - 0.5);
  float wings = pow(abs(2.0 * x - 1.0), 1.7);
  float altitude = uv.y - curtainHem(x) + roughness;
  float pleat = square(0.5 + 0.5 * sin(17.0 * x + 0.7 - 1.9 * altitude));
  float swell = 0.073 + 0.11 * wings + 0.173 * pleat;
  float wash = smoothstep(-0.059, -0.016, altitude) * (1.0 - smoothstep(0.008, swell, altitude));
  float glaze = smoothstep(-0.041, 0.019, altitude + 0.043 * sin(15.0 * x))
    * (1.0 - smoothstep(0.038, 0.153 + 0.059 * wings, altitude));
  float tide = exp(-square((altitude + 0.022 + 0.019 * sin(18.0 * x)) / 0.011))
    * (0.27 + 0.73 * cloud);
  float overlap = exp(-square((altitude - 0.043 + 0.036 * sin(16.0 * x - 1.1)) / 0.009))
    * glaze * (0.28 + 0.72 * feather);
  float along = x - rayLean(x, altitude, 0.0);
  float column = noise(vec2(21.0 * along, 2.7 * altitude));
  float rays = 0.5 + 0.5 * cos(97.0 * along + sin(27.0 * along));
  float rayHeight = 0.12 + 0.24 * column + 0.15 * wings + 0.051 * rays;
  float veil = smoothstep(0.014, 0.081, altitude)
    * (1.0 - smoothstep(0.074, rayHeight, altitude))
    * (0.28 + 0.72 * column) * (0.48 + 0.52 * rays);
  float hue = x + (fiber - 0.5) * 0.022;
  float seam = (1.0 - smoothstep(0.018, 0.125, altitude)) * 0.75;
  vec3 ink = pigmentRecipe(mix(ribbonColor(hue), seamColor(hue), seam));
  vec3 violet = pigmentRecipe(mix(appViolet[2], appViolet[1], smoothstep(0.05, 0.72, x)));
  float upper = smoothstep(0.055, 0.29, altitude + 0.025 * pleat);
  vec3 heightInk = mix(ink, violet, upper * (0.48 + 0.34 * column));
  float body = wash * (0.100 + cloud * 0.081) + glaze * (0.032 + fiber * 0.046)
    + tide * 0.052;
  vec3 pigment = heightInk * body + mix(ink, violet, 0.29 + 0.60 * upper) * veil * 0.17;
  pigment += pigmentRecipe(seamColor(hue)) * overlap * 0.075;
  return vec4(pigment, 0.058 * tide + 0.045 * overlap);
}
`,X={jade:[`#3bc7a0`,`#4be6b0`,`#85efbd`,`#d6c580`,`#db9b91`],violet:[`#d384ba`,`#de8fc5`,`#ba83f6`,`#9676e9`,`#7d83d7`],blue:[`#7a89dc`,`#76a8fa`,`#73e3d1`,`#7ca4e5`],seam:[[`#6eae99`,0],[`#d8c276`,20],[`#d19570`,37],[`#c47a96`,52],[`#ab82d0`,72],[`#7f99d8`,88],[`#6eae99`,100]]},Fr=e=>[1,3,5].map(t=>Number.parseInt(e.slice(t,t+2),16)/255);function Z(e){let[t=1,n=1,r=1]=Fr(e).map(e=>-Math.log(Math.max(.05,e))),i=Math.min(t,n,r)*.66,a=t+n+r-3*i;return[(t-i)/a,(n-i)/a,(r-i)/a]}var Ir=Z(X.jade[1]),Lr=Z(X.seam[1][0]),Rr=Z(X.seam[2][0]),zr=Z(X.violet[1]),Br=Z(X.violet[2]),Vr=Z(X.blue[1]),Q=Z(X.blue[2]);function Hr(e,t){let n=t.map(e=>`vec3(${Fr(e).map(e=>e.toFixed(6)).join(`, `)})`);return`const vec3 ${e}[${n.length}] = vec3[${n.length}](${n.join(`, `)});`}var Ur=X.seam.slice(1).map(([,e],t)=>{let n=((X.seam[t]?.[1]??0)/100).toFixed(2),r=(e/100).toFixed(2);return`ink = mix(ink, appSeam[${t+1}], clamp((x - ${n}) / (${r} - ${n}), 0.0, 1.0));`}),Wr=`
${Hr(`appJade`,X.jade)}
${Hr(`appViolet`,X.violet)}
${Hr(`appBlue`,X.blue)}
${Hr(`appSeam`,X.seam.map(([e])=>e))}
vec3 seamColor(float x) {
  vec3 ink = appSeam[0];
  ${Ur.join(`
  `)}
  return ink;
}
`,Gr=[{x:.391,y:.197,tilt:-.48,colors:[Ir,Q]},{x:.512,y:.157,tilt:.14,colors:[Q,Br]},{x:.592,y:.23,tilt:.18,colors:[Vr,Br]},{x:.647,y:.185,tilt:.45,colors:[zr,Vr]},{x:.786,y:.29,tilt:.7,colors:[Br,Q]},{x:.913,y:.345,tilt:.39,colors:[Vr,Ir]},{x:.186,y:.355,tilt:-.48,colors:[Ir,Q]},{x:.277,y:.285,tilt:-.7,colors:[Ir,Rr]}],Kr=[Q,Lr,zr,Vr,Rr,Ir,Br];function qr(e){return Kr[e%Kr.length]??Q}var Jr=1.55;function Yr(e,t){let n=Math.floor(e/Jr),r=Gr[n%Gr.length];if(!r)return;let i=e-n*Jr;for(let[e,n]of r.colors.entries()){let a=(i-e*.29)/.98;if(a<=0||a>=1)continue;let o=(e-.5)*(.06-.032*a)+.086*(a-.5);t({x:r.x+o,y:r.y+2*o*r.tilt+.035*a-.019,tilt:r.tilt,load:Math.sin(Math.PI*a)*.009,radius:.061+.021*a,pigment:n})}}var Xr=`uniform sampler2D uWet;
uniform sampler2D uStain;
uniform vec2 uSize;
uniform vec2 uPixelGrid; // Pitch and gutter in whole framebuffer pixels.
uniform float uCrop;
uniform float uCurtainScale;
uniform float uTime;
uniform vec2 uHorizon; // Height at the sides and rise at the center.
uniform vec4 uWakes[2]; // Contact point, material time, strength.
uniform float uWakeAge[2];
out vec4 outColor;

const vec3 ground = vec3(19, 19, 28) / 255.0;
// Sampled from the Figma Stack mark's three colored layers.
const vec3 leaf = vec3(147, 167, 82) / 255.0;
const vec3 amber = vec3(229, 176, 67) / 255.0;
const vec3 orange = vec3(210, 110, 49) / 255.0;
const vec3 coral = vec3(210, 92, 59) / 255.0;
const vec3 rose = vec3(188, 73, 94) / 255.0;
const vec3 violet = vec3(114, 82, 156) / 255.0;
const vec3 cobalt = vec3(73, 84, 154) / 255.0;
const vec3 teal = vec3(56, 101, 132) / 255.0;

// Positions and brightness from the lower left. The last two are in the navbar band.
const vec3 stars[12] = vec3[12](
  vec3(0.07, 0.72, 0.29), vec3(0.16, 0.91, 0.13), vec3(0.22, 0.48, 0.18),
  vec3(0.32, 0.82, 0.19), vec3(0.46, 0.93, 0.12), vec3(0.71, 0.87, 0.15),
  vec3(0.79, 0.63, 0.27), vec3(0.88, 0.79, 0.14), vec3(0.94, 0.46, 0.24),
  vec3(0.075, 0.86, 0.15), vec3(0.27, 0.19, 0.17), vec3(0.64, 0.78, 0.14)
);

vec3 nightSky(vec2 cell, vec2 gridSize, float exposure) {
  float starlight = 0.0;
  float headerBottom = 1.0 / uCurtainScale;
  for (int i = 0; i < stars.length(); i++) {
    vec3 star = stars[i];
    float y = i < stars.length() - 2 ? star.y * headerBottom : mix(headerBottom, 1.0, star.y);
    vec2 starCell = floor(vec2(star.x, y) * gridSize);
    if (all(equal(cell, starCell))) starlight = max(starlight, stars[i].z);
  }
  const vec3 starColor = vec3(194, 181, 219) / 255.0;
  vec3 dark = mix(ground, cobalt, 0.026 * smoothstep(0.78, 1.0, exposure));
  return mix(dark, starColor, starlight);
}

float pixelLight(vec3 color) {
  return dot(color, vec3(0.2126, 0.7152, 0.0722));
}

vec3 stackRibbon(float x, float altitude) {
  vec3 warm = mix(amber, mix(orange, coral, smoothstep(0.24, 0.47, x)), smoothstep(0.14, 0.36, x));
  warm = mix(leaf, warm, smoothstep(0.04, 0.22, x) * (1.0 - 0.46 * smoothstep(0.06, 0.29, altitude)));
  vec3 cool = mix(rose, violet, smoothstep(0.56, 0.74, x));
  cool = mix(cool, cobalt, smoothstep(0.76, 0.96, x));
  return mix(warm, cool, smoothstep(0.42, 0.61, x));
}

// Cyan, magenta and yellow absorb different parts of the light. The
// reflectance of a mix comes from its pigment recipe and pooled density.
vec3 glazeColor(vec3 recipe, float density) {
  const mat3 absorb = mat3(
    3.20, 0.23, 0.08,
    0.09, 3.02, 0.39,
    0.06, 0.46, 3.50
  );
  return exp(-absorb * recipe * density);
}

// A cubic B-spline reconstructs the wash between simulation cells.
// Pair its nonnegative weights to use the hardware's linear filtering.
vec4 smoothPaint(sampler2D paint, vec2 uv) {
  vec2 size = vec2(textureSize(paint, 0));
  vec2 point = uv * size - 0.5;
  vec2 cell = floor(point);
  vec2 t = fract(point);
  vec2 a = 1.0 - t;
  vec2 w0 = a * a * a / 6.0;
  vec2 w1 = (4.0 + t * t * (3.0 * t - 6.0)) / 6.0;
  vec2 w2 = (4.0 + a * a * (3.0 * a - 6.0)) / 6.0;
  vec2 w3 = t * t * t / 6.0;
  vec2 left = w0 + w1;
  vec2 right = w2 + w3;
  vec2 lo = (cell - 0.5 + w1 / left) / size;
  vec2 hi = (cell + 1.5 + w3 / right) / size;
  vec4 lower = mix(texture(paint, lo), texture(paint, vec2(hi.x, lo.y)), right.x);
  vec4 upper = mix(texture(paint, vec2(lo.x, hi.y)), texture(paint, hi), right.x);
  return mix(lower, upper, right.y);
}

vec4 crossingWash(vec2 paper, float time) {
  // The distant sheet sweeps diagonally behind the near wash. Its
  // stronger right-hand turn and slower folds create two depths.
  float x = paper.x;
  float phase = 10.8 * x - 1.10 * time;
  float sweep = 0.14 + 0.39 * x + 0.155 * square(x);
  float edge = sweep + 0.054 * sin(phase + 0.71) + 0.10 * exp(-square((x - 0.23) / 0.22));
  float altitude = paper.y - edge;
  float along = x - rayLean(x, altitude, time * 0.63);
  float ray = 0.5 + 0.5 * cos(84.0 * along + 1.18 * sin(8.3 * along) + 0.95 * time);
  float broad = noise(vec2(17.0 * along, 3.4 * altitude));
  float height = altitude + 0.013 * (broad - 0.5);
  float twist = 0.5 + 0.5 * cos(phase - 2.7 * height);
  float body = smoothstep(-0.044, 0.005, height)
    * (1.0 - smoothstep(0.026, 0.081 + 0.15 * twist + 0.14 * ray, height));
  float lip = exp(-square((height - 0.004) / 0.013));
  float overlap = exp(-square((height - 0.047 - 0.022 * sin(phase + 1.3)) / 0.021));
  vec3 blue = mix(appBlue[1], appBlue[2], smoothstep(0.79, 1.0, x));
  vec3 swatch = mix(blue, appViolet[2], smoothstep(0.17, 0.63, x) * (1.0 - smoothstep(0.72, 1.0, x)));
  vec3 glaze = glazeColor(pigmentRecipe(swatch), 0.55 + 0.25 * lip);
  vec3 light = mix(glaze, swatch, 0.62 + 0.30 * twist);
  float focus = smoothstep(0.04, 0.38, abs(x - 0.50));
  float belowCopy = 1.0 - smoothstep(0.43, 0.63, paper.y);
  float depth = mix(0.66 * belowCopy, 1.0, focus);
  float inkDepth = (0.64 + 0.36 * broad) * mix(1.0, 0.47 + 0.53 * ray, smoothstep(0.025, 0.135, height));
  // When the far sheet turns toward us, its bright bank shows through the veil.
  float glow = exp(-square((height - 0.008) / 0.046));
  float opacity = (body * (0.27 + 0.26 * twist) + body * overlap * 0.17
    + lip * (0.10 + 0.23 * square(twist)) + glow * 0.12 * twist) * depth * inkDepth;
  return vec4(light, opacity);
}

float curtainWake(vec2 sheet, float altitude) {
  float light = 0.0;
  for (int i = 0; i < 2; i++) {
    float age = uWakeAge[i];
    if (uWakes[i].w == 0.0 || age >= 1.52) continue;
    vec4 contact = uWakes[i];
    vec2 source = curtainPaper(contact.xy, contact.z);
    float climb = 0.045 + 0.23 * (1.0 - exp(-1.65 * age));
    float band = exp(-square((altitude - climb) / 0.14));
    float spread = abs(sheet.x - source.x) - 0.13 * age;
    float wave = exp(-square(spread / (0.035 + 0.015 * age)));
    float fade = smoothstep(0.0, 0.11, age) * (1.0 - smoothstep(0.55, 1.52, age));
    light += contact.w * fade * wave * band;
  }
  return min(light, 1.0);
}

// Light travels through the broad faces of the folds. The narrow band
// forms inside the wet paper edge, with a softer glow around it.
vec3 transmittedLight(
  float altitude, vec3 seam, vec3 ribbon, float face, float veil, float wake, float load
) {
  float ridge = 0.015 + 0.046 * face;
  float rise = altitude - ridge;
  float band = exp(-square(rise / (0.024 + 0.028 * face)));
  float shoulder = exp(-square((rise - 0.028) / 0.018)) * square(face);
  float halo = exp(-square(rise / 0.128));
  float backlit = smoothstep(0.016, 0.19, load);
  vec3 rimColor = mix(seam, ribbon, 0.14 + 0.19 * face);
  vec3 ridgeLight = rimColor * rimColor * band * (0.19 + 1.19 * face);
  vec3 transmitted = ribbon * ribbon * (0.33 * shoulder + 0.28 * veil * face);
  vec3 scatteredLight = ribbon * ribbon * halo * (0.10 + 0.35 * face);
  vec3 liftedLight = ribbon * ribbon * wake * (0.22 + 0.18 * halo);
  return (ridgeLight + transmitted + liftedLight) * backlit
    + scatteredLight * (0.33 + 0.67 * backlit);
}

void main() {
  vec2 screen = gl_FragCoord.xy / uSize;
  float horizon = uHorizon.x + uHorizon.y * (1.0 - square(2.0 * screen.x - 1.0));
  float aboveHorizon = (screen.y - horizon) * uSize.y;

  // Sample the field on a screen grid, independent of the curtain projection.
  vec2 cellPoint = gl_FragCoord.xy / uPixelGrid.x;
  vec2 cell = floor(cellPoint);
  vec2 gridSize = uSize / uPixelGrid.x;
  vec2 samplePoint = min((cell + 0.5) / gridSize, 1.0 - 0.5 / uSize);
  float exposure = hash(cell);
  vec3 sky = nightSky(cell, gridSize, exposure);
  vec2 paper = vec2(0.5 + (samplePoint.x - 0.5) * uCrop, samplePoint.y * uCurtainScale);
  vec2 paperPlane = paper * vec2(2, 1);
  vec4 back = crossingWash(vec2(paper.x, curtainHeight(paper.y / 0.92)), uTime);
  vec3 background = mix(ground, back.rgb, back.a);

  vec2 uv = curtainPaper(paper, uTime);
  vec4 wet = smoothPaint(uWet, uv);
  vec4 stain = smoothPaint(uStain, uv);
  float hydration = smoothstep(0.035, 0.46, wet.a);
  float tide = smoothstep(0.008, 0.077, stain.a);

  // Trace grain only at a dry pigment bank, anchored to the paper.
  // The pixel footprint keeps small-screen edges from sparkling.
  float pixelWidth = max(2.0 * uCrop / uSize.x, 1.0 / uSize.y);
  float pores = 0.5 - noise(paperPlane * vec2(255, 220));
  float poreVisibility = 1.0 - smoothstep(0.42, 1.08, pixelWidth * 255.0);
  float granulation = 0.22 * tide * (1.0 - hydration) * pores * poreVisibility;
  vec3 dryPigment = stain.rgb * (1.0 + vec3(1.00, 0.47, 0.70) * granulation);
  float dryLoad = dot(dryPigment, vec3(1));
  float wetLoad = dot(wet.rgb, vec3(1));

  // Tall soft pleats rise from the same hem as the pigment. They carry
  // light up the curtain and travel with its slower folds.
  float altitude = uv.y - curtainHem(uv.x);
  float phase = curtainTurn(paper.x, uTime);
  float fold = square(0.5 + 0.5 * cos(phase + 0.63 + 3.7 * altitude));
  float sweep = openingSweep(paper.x, uTime);
  float face = min(1.0, 0.70 * fold + 0.42 * sweep);
  float lift = smoothstep(0.012, 0.25, altitude);
  float along = uv.x - rayLean(uv.x, altitude, uTime);
  float pleat = noise(vec2(22.0 * along, 2.8 * altitude));
  float rays = 0.5 + 0.5 * cos(108.0 * along + 1.14 * sin(28.0 * along - uTime) - 1.35 * uTime);
  float curtains = lift * (0.25 + 0.75 * smoothstep(0.24, 0.86, rays)) * (0.54 + 0.46 * pleat);
  float wake = curtainWake(uv, altitude) * (0.68 + 0.32 * rays);
  float bank = exp(-square((altitude - 0.028) / 0.071)) * (0.48 + 0.52 * fold);
  float light = curtains * 0.17 + wake * 0.17 + 0.046 * bank;
  float dryDensity = 0.45 + dryLoad * 0.44 + tide * 0.47 - fold * 0.080 - light;
  float wetDensity = 0.49 + wetLoad * 0.46 - hydration * 0.11 - light;
  vec3 dryGlaze = glazeColor(dryPigment / max(dryLoad, 0.001), dryDensity);
  vec3 wetGlaze = glazeColor(wet.rgb / max(wetLoad, 0.001), wetDensity);

  // Catch light on the turning edge and in the shallow surface film.
  // The narrow dark tide stays visible under the broader reflection.
  vec2 lower = uv - vec2(0, 0.013);
  vec4 wetBelow = smoothPaint(uWet, lower);
  float below = dot(wetBelow.rgb + smoothPaint(uStain, lower).rgb, vec3(1));
  float materialLoad = dot(wet.rgb + stain.rgb, vec3(1));
  float hem = smoothstep(0.013, 0.14, materialLoad - below);
  float litEdge = hem * (0.19 + 0.21 * fold + 0.34 * sweep) * (1.0 - 0.64 * tide);
  float shallow = hydration * (1.0 - smoothstep(0.41, 0.88, wet.a));
  float meniscus = smoothstep(-0.01, 0.11, wet.a - wetBelow.a);
  float sheen = shallow * (0.13 + 0.20 * meniscus + 0.13 * fold);
  vec3 seam = seamColor(uv.x);
  vec3 ribbon = ribbonColor(uv.x);
  vec3 swatch = mix(seam, ribbon, smoothstep(0.02, 0.19, altitude));
  vec3 paperLight = mix(vec3(0.92, 0.96, 0.99), swatch, 0.53);
  dryGlaze = mix(dryGlaze, swatch, (0.15 + 0.13 * bank) * (1.0 - 0.28 * tide));
  dryGlaze = mix(dryGlaze, mix(sqrt(dryGlaze), paperLight, 0.32), min(0.94, 0.35 + litEdge + 0.10 * bank + 0.22 * curtains + 0.46 * wake));
  wetGlaze = mix(wetGlaze, mix(sqrt(wetGlaze), paperLight, 0.32), min(0.94, 0.31 + sheen + 0.30 * litEdge + 0.075 * bank + 0.32 * wake));

  // The fresh wash is a transparent glaze above the color already in the paper.
  float thickness = 1.0 + 0.39 * curtains + 0.33 * wake;
  float center = exp(-square((paper.x - 0.5) / 0.22));
  float shaded = 1.0 - 0.49 * center * smoothstep(0.45, 0.71, paper.y);
  float dryCover = (1.0 - exp(-dryLoad * 5.8 * thickness)) * (0.90 + 0.06 * fold) * shaded;
  float wetCover = (1.0 - exp(-wetLoad * 5.1 * thickness)) * (0.83 + 0.10 * (1.0 - hydration)) * shaded;
  vec3 dried = mix(background, dryGlaze, dryCover);
  vec3 color = mix(dried, wetGlaze * mix(vec3(1), sqrt(dryGlaze), 0.21 * dryCover), wetCover);
  vec3 lightThroughPaper = transmittedLight(altitude, seam, ribbon, face, curtains, wake, materialLoad);
  // Screen the scattered light into the image without clipping the app palette.
  color += (1.0 - color) * (1.0 - exp(-lightThroughPaper * shaded));
  // Use the continuous light as coverage for the logo's colored pixels.
  // A stationary, per-cell exposure breaks up dim edges as the folds pass.
  float lightAmount = max(0.0, pixelLight(color - background));
  float frontAmount = clamp((lightAmount - 0.019 * exposure) * (1.62 + 0.46 * exposure), 0.0, 1.0);
  float backAmount = clamp(back.a * (1.02 + 0.30 * exposure), 0.0, 1.0);
  vec3 farRibbon = mix(teal, violet, smoothstep(0.18, 0.67, paper.x));
  farRibbon = mix(farRibbon, cobalt, smoothstep(0.71, 0.97, paper.x));
  // The sky ends at the horizon. Paint still shows wherever pigment lands.
  float visible = smoothstep(-0.50, 0.50, aboveHorizon);
  vec3 pixels = mix(ground, mix(sky, farRibbon, backAmount), visible);
  float coverage = frontAmount * mix(smoothstep(0.002, 0.02, materialLoad), 1.0, visible);
  pixels = mix(pixels, stackRibbon(paper.x, altitude), coverage);
  float cellFill = 1.0 - uPixelGrid.y / uPixelGrid.x;
  if (any(greaterThanEqual(fract(cellPoint), vec2(cellFill)))) pixels = ground;

  vec3 edge = mix(ground, violet, 0.23);
  float hairline = 1.0 - smoothstep(0.0, 1.15, abs(aboveHorizon));
  outColor = vec4(mix(pixels, edge, 0.82 * hairline), 1);
}
`,Zr=384,Qr=192,$r=1/30,$=.21,ei=12,ti=.52,ni=.66*$,ri=ti*$,ii=`#version 300 es
precision highp float;
`,ai=`${ii}
void main() {
  vec2 corner = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  gl_Position = vec4(2.0 * corner - 1.0, 0.0, 1.0);
}`;function oi(e,t,n,r){let i=e.createShader(n);if(!i)throw Error(`Cannot allocate watercolor shader`);e.shaderSource(i,r),e.compileShader(i),e.attachShader(t,i),e.deleteShader(i)}function si(e,t,n){let r=e.getContext(`webgl2`,{alpha:!1,antialias:!1,depth:!1});if(!r?.getExtension(`EXT_color_buffer_float`))throw Error(`Floating-point watercolor buffers unavailable`);let i=r,a=[],o=[],s=[],c;function l(){c?.release();for(let e of a)i.deleteProgram(e);for(let e of o)i.deleteTexture(e);for(let e of s)i.deleteFramebuffer(e)}function u(e){let t=i.createProgram();if(!t)throw Error(`Cannot allocate watercolor program`);if(a.push(t),oi(i,t,i.VERTEX_SHADER,ai),oi(i,t,i.FRAGMENT_SHADER,ii+Wr+Pr+Mr+e),i.linkProgram(t),!i.getProgramParameter(t,i.LINK_STATUS))throw Error(i.getProgramInfoLog(t)??`Cannot link watercolor program`);i.useProgram(t);let n=e=>i.getUniformLocation(t,e);return i.uniform1i(n(`uWet`),0),i.uniform1i(n(`uStain`),1),{program:t,uniform:n}}function d(){let e=i.createFramebuffer();if(!e)throw Error(`Cannot allocate watercolor framebuffer`);s.push(e),i.bindFramebuffer(i.FRAMEBUFFER,e);let t=[i.COLOR_ATTACHMENT0,i.COLOR_ATTACHMENT1].map(e=>{let t=i.createTexture();if(!t)throw Error(`Cannot allocate watercolor texture`);return o.push(t),i.bindTexture(i.TEXTURE_2D,t),i.texStorage2D(i.TEXTURE_2D,1,i.RGBA16F,Zr,Qr),i.texParameteri(i.TEXTURE_2D,i.TEXTURE_MIN_FILTER,i.LINEAR),i.texParameteri(i.TEXTURE_2D,i.TEXTURE_MAG_FILTER,i.LINEAR),i.texParameteri(i.TEXTURE_2D,i.TEXTURE_WRAP_S,i.CLAMP_TO_EDGE),i.texParameteri(i.TEXTURE_2D,i.TEXTURE_WRAP_T,i.CLAMP_TO_EDGE),i.framebufferTexture2D(i.FRAMEBUFFER,e,i.TEXTURE_2D,t,0),t});if(i.drawBuffers([i.COLOR_ATTACHMENT0,i.COLOR_ATTACHMENT1]),i.checkFramebufferStatus(i.FRAMEBUFFER)!==i.FRAMEBUFFER_COMPLETE)throw Error(`Watercolor framebuffer incomplete`);return i.clearColor(0,0,0,0),i.clear(i.COLOR_BUFFER_BIT),{target:e,layers:t}}let f,p,m,h;try{f=u(Nr),i.uniform2f(f.uniform(`uGrid`),Zr,Qr),i.uniform1f(f.uniform(`uRate`),$),p=u(Xr),m=d(),h=d()}catch(e){throw l(),e}try{c=jr(i,e,t,u(Ar))}catch{}let ee=p.uniform(`uSize`),te=p.uniform(`uPixelGrid`),g=p.uniform(`uCrop`),_=p.uniform(`uCurtainScale`),v=p.uniform(`uHorizon`),ne=f.uniform(`uTime`),re=p.uniform(`uTime`),y=p.uniform(`uWakes[0]`),b=p.uniform(`uWakeAge[0]`),ie=f.uniform(`uAmbientCount`),ae=f.uniform(`uSeed`),oe=f.uniform(`uDropCount`),x=f.uniform(`uDrops[0]`),se=f.uniform(`uInks[0]`),ce=f.uniform(`uRise[0]`),le=new Float32Array(48),S=new Float32Array(48),ue=new Float32Array(24),C=[],de=new Float32Array(8),w=new Float32Array(2),fe=0,pe=-1/0,T=0,E=0,D=5,O=1,k=0,A=0,j=0,M=1,me=1,he=0,N=qr(0),P;function ge(){m.layers.forEach((e,t)=>{i.activeTexture(i.TEXTURE0+t),i.bindTexture(i.TEXTURE_2D,e)})}function _e(e,t=0,n=0){T>=ei||(le.set([e.x,e.y,e.tilt,e.load],4*T),S.set([...e.pigment,e.radius],4*T),ue.set([t,n],2*T),T+=1)}function ve(e=!1){T=0;let t=0;if(!e){for(E+=$r*$,Yr(E,e=>_e({...e,load:e.load*$})),t=T;C[0]&&E-C[0].startedAt>=ri;)C.shift();for(let e of C){let t=E-e.startedAt,n=t/ri,r=e.load*($r/ti)*(1.27-.54*n);_e({...e,load:r},t,n)}}i.bindFramebuffer(i.FRAMEBUFFER,h.target),i.viewport(0,0,Zr,Qr),i.useProgram(f.program),ge(),i.uniform1i(ae,Number(e)),i.uniform1f(ne,E),i.uniform1i(ie,t),i.uniform1i(oe,T),i.uniform4fv(x,le),i.uniform4fv(se,S),i.uniform2fv(ce,ue),i.drawArrays(i.TRIANGLES,0,3),[m,h]=[h,m]}function F(t=!0){i.bindFramebuffer(i.FRAMEBUFFER,null),i.viewport(0,0,e.width,e.height),i.useProgram(p.program),ge(),i.uniform2f(ee,e.width,e.height),i.uniform2f(te,D,O),i.uniform1f(g,M),i.uniform1f(_,me),i.uniform2f(v,A,j),i.uniform1f(re,E);for(let e=0;e<w.length;e++)w[e]=(E-(de[4*e+2]??0))/$;i.uniform4fv(y,de),i.uniform1fv(b,w),i.drawArrays(i.TRIANGLES,0,3),t&&c?.draw()}function I(){let t=Math.max(1,e.clientWidth),r=Math.max(1,e.clientHeight),i=Math.max(1,r-n.offsetHeight);me=r/i,M=Math.min(1,Math.max(.7,t/(Zr/Qr*i)));let a=e.dataset.horizon!==`none`;A=a?1/r:-1,j=a?Math.min(27,.022*t)/r:0;let o=Math.min(2,Math.sqrt(4e6/(t*r))),s=devicePixelRatio,l=s/Math.ceil(s/o),u=Number.isInteger(s)&&l>=1?Math.floor(l):l,d=Math.max(1,Math.round(t*u)),f=Math.max(1,Math.round(r*u)),p=Number.parseFloat(getComputedStyle(e).getPropertyValue(`--aurora-pitch`))||5;O=Math.max(1,Math.round(u)),D=Math.max(O+1,Math.round(p*u)),(e.width!==d||e.height!==f)&&(e.width=d,e.height=f),c?.resize(),F()}function ye(){let e=performance.now(),t=r=>{if(k+=Math.min(.1,Math.max(0,(r-e)/1e3)),e=r,k>=$r){for(;k>=$r;)ve(),k-=$r;F()}n=requestAnimationFrame(t)},n=requestAnimationFrame(t);return()=>cancelAnimationFrame(n)}function be(){P=void 0}function xe(e,t,n,r,i){if(e<0||e>1||t<0||t>1){be();return}let a=P,o=.5+(e-.5)*M,s=t*me,c=r||!a||n-a.time>.23;if(c&&(N=qr(he++),P={x:o,y:s,time:n},!r))return;let l=c||!a?0:o-a.x,u=c||!a?0:s-a.y,d=Math.hypot(2*l,u);if(!r&&d<.023)return;P={x:o,y:s,time:n},(r||E-pe>=ni)&&(de.set([o,s,E,.52+.45*i],4*fe),fe=(fe+1)%w.length,pe=E);let f=Math.min(5,Math.max(1,Math.ceil(d/.035))),p=Math.max(-1,Math.min(1,2*l/.085));for(let e=1;e<=f;e++){let t=1-e/f;C.length>=10&&C.shift(),C.push({x:o-t*l,y:s-t*u,tilt:p,load:(r?.22:.078)*(.66+i*.55),radius:r?.024:.018,pigment:N,startedAt:E})}}try{if(ve(!0),i.getError()!==i.NO_ERROR)throw Error(`Cannot seed watercolor buffers`);if(I(),i.getError()!==i.NO_ERROR&&(!c||(c.release(),c=void 0,F(),i.getError()!==i.NO_ERROR)))throw Error(`Cannot present watercolor buffers`);return{resize:I,animate:ye,release:l,point:xe,leave:be,alignGlass(e){c?.align(e)&&F()},copyFrame(t){return F(!1),t.drawImage(e,0,0,t.canvas.width,t.canvas.height),c?.draw(),{pitch:D,gutter:O,width:e.width,height:e.height}}}}catch(e){throw l(),e}}function ci(e,t,n){return Jt(kr(Or(Dr({try:()=>si(e,t,n),catch:e=>({_tag:`AuroraUnavailable`,cause:e})}))))}export{ci as openWatercolor};