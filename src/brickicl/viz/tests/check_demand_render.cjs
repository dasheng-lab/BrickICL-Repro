const fs=require('fs'),vm=require('vm'),assert=require('assert');
let code=fs.readFileSync(process.argv[2],'utf8');
if(code.includes('<html')){const start=code.indexOf('// Draw only after a visible change.');const end=code.indexOf("document.addEventListener('input', requestRender);",start);assert(start>=0&&end>=0);code=code.slice(start,code.indexOf('requestRender();',end)+16);}
let queue=[],draws=0,changed=false,intersection;const listeners={};
const context={scene:{},camera:{},stage:{},document:{hidden:false,addEventListener:(k,f)=>listeners[k]=f},
 controls:{autoRotate:false,update:()=>{const v=changed;changed=false;return v;},addEventListener:(k,f)=>listeners['controls:'+k]=f},
 renderer:{domElement:{},render:()=>draws++},requestAnimationFrame:f=>queue.push(f),
 ResizeObserver:class{constructor(f){this.f=f}observe(){}},
 IntersectionObserver:class{constructor(f){intersection=f}observe(){}}};
vm.createContext(context);vm.runInContext(code,context);
const tick=()=>{assert(queue.length<=1);const f=queue.shift();if(f)f()};
assert.equal(queue.length,1);tick();assert.equal(draws,1);assert.equal(queue.length,0);
listeners.click();listeners.input();listeners['controls:change']();assert.equal(queue.length,1);tick();assert.equal(queue.length,0);
changed=true;listeners.click();tick();assert.equal(queue.length,1);tick();assert.equal(queue.length,0);
context.controls.autoRotate=true;listeners.click();tick();assert.equal(queue.length,1);
context.controls.autoRotate=false;tick();assert.equal(queue.length,0);
context.document.hidden=true;listeners.click();assert.equal(queue.length,0);
context.document.hidden=false;listeners.visibilitychange();tick();assert.equal(queue.length,0);
intersection([{isIntersecting:false}]);listeners.click();assert.equal(queue.length,0);
intersection([{isIntersecting:true}]);tick();assert.equal(queue.length,0);
console.log(JSON.stringify({static_frames_stop:true,events_coalesced:true,damping_settles:true,rotation_continues:true,hidden_and_offscreen_pause:true}));
