// Verify controls and iframe reuse without launching a browser or WebGL.
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const html=fs.readFileSync(process.argv[2],'utf8');
const board=process.argv[3]?JSON.parse(fs.readFileSync(process.argv[3],'utf8')):{arms:Object.fromEntries(['pt','mpt','fpt','sft','msft','fsft'].map(k=>[k,k])),source_order:['114','458'],sources:{}};
if(!process.argv[3])for(const source of board.source_order){const c={label:source,caption:'Synthetic fixture',primes:{}};for(const p of ['0','1']){const conditions={};for(const condition of ['original','stretched','ablated'])conditions[condition]={label:condition,prefix_parts:2,target_parts:3,input_sha256:'fixture',input:'input.mpd',reference:'reference.mpd',outputs:Object.fromEntries(Object.keys(board.arms).map(a=>[a,[0,1,2,3].map(i=>({file:`${source}/${p}/${condition}/${a}/${i}.mpd`,pose_f1:.5,node_f1:.5,n_generated:3,parse_ok:i!==3,eos_emitted:true}))]))};c.primes[p]={conditions};}board.sources[source]=c;}
const code=html.match(/<script>([\s\S]*?)<\/script>/)[1];
const created=[],elements={},events={};
class Element{
 constructor(tag){this.tag=tag;this.children=[];this.dataset={};this.style={};this.attributes={};if(tag==='iframe')this.contentWindow={messages:[],postMessage(m){this.messages.push(m)}};created.push(this)}
 append(...children){for(const c of children){this.children.push(c);c.parentElement=this}}
 setAttribute(k,v){this.attributes[k]=v}
 querySelector(s){return this.children.find(c=>'.'+c.className===s)}
}
const conditions=['original','stretched','ablated'].map(c=>{const e=new Element('button');e.dataset.condition=c;return e});
const document={getElementById:id=>elements[id]||(elements[id]=new Element(id)),
 createElement:tag=>new Element(tag),querySelectorAll:s=>s==='iframe'?created.filter(e=>e.tag==='iframe'):conditions};
const context={document,URLSearchParams,location:{search:'?source=114&prime=0',origin:'http://localhost'},history:{replaceState(){}},
 addEventListener:(k,f)=>events[k]=f,fetch:()=>Promise.resolve({ok:true,json:()=>Promise.resolve(board)}),console};
vm.createContext(context);vm.runInContext(code,context);
(async()=>{
 await new Promise(setImmediate);
 const initial=created.filter(e=>e.tag==='iframe');assert.equal(initial.length,6);
 let states=0;
 for(const source of board.source_order){
  elements.source.value=source;elements.source.onchange();
  for(const prime of ['0','1']){
   elements.prime.value=prime;elements.prime.onchange();
   for(const b of conditions){b.onclick();
    for(let sample=0;sample<4;sample++){
     elements.sample.value=String(sample);elements.sample.onchange();
     const expected=board.sources[source].primes[prime].conditions[b.dataset.condition].outputs;
     const frames=created.filter(e=>e.tag==='iframe');assert.deepEqual(frames,initial);
     assert.equal(elements.grid.children.length,6);
     for(const [i,arm] of Object.keys(board.arms).entries()){
      const f=frames[i];assert.equal(f.dataset.file,expected[arm][sample].file);
      assert(f.src.startsWith('./?embed=1&v=unified#'));
      events.message({origin:'http://localhost',source:f.contentWindow,data:{type:'bricknet-viewer-ready',file:f.dataset.file}});
      assert.equal(f.dataset.ready,'true');assert.equal(f.style.visibility,'visible');
     }
     states++;
    }
   }
  }
 }
 elements.only.onclick();elements.reset.onclick();
 assert(initial.every(f=>f.contentWindow.messages.at(-1).reset===true));
 console.log(JSON.stringify({sources:board.source_order.length,control_states_checked:states,iframe_instances_created:initial.length,iframe_reuse:true,browser_launched:false}));
})().catch(e=>{console.error(e);process.exitCode=1});
