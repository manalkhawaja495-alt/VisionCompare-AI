import * as ort from './vendor/ort.wasm.min.mjs';
ort.env.wasm.numThreads=1;
ort.env.wasm.proxy=false;
ort.env.wasm.wasmPaths=new URL('./vendor/', import.meta.url).href;
const asset=(path)=>new URL(path,import.meta.url).href;
let metadata,labels;
async function json(path) {
  const response=await fetch(asset(path));
  if(!response.ok) throw Error('Cannot load '+path+' ('+response.status+')');
  return response.json();
}
async function infer(spec,input) {
  postMessage({type:'progress',message:'Loading '+spec.name+'… The first download may take a minute.'});
  const session=await ort.InferenceSession.create(asset(spec.onnx_file),{
    executionProviders:['wasm'],graphOptimizationLevel:'all'
  });
  try {
    postMessage({type:'progress',message:'Running '+spec.name+' on this device…'});
    const tensor=new ort.Tensor('float32',input,[1,3,224,224]);
    const start=performance.now();
    const outputs=await session.run({image:tensor});
    const latency_ms=performance.now()-start;
    const data=Array.from(outputs.logits.data);
    if(data.length!==1000||!data.every(Number.isFinite))throw Error('Invalid model output');
    const max=Math.max(...data),exp=data.map(v=>Math.exp(v-max));
    const total=exp.reduce((a,b)=>a+b,0);
    const top5=exp.map((v,index)=>({index,label:labels[index],confidence:v/total*100})).sort((a,b)=>b.confidence-a.confidence).slice(0,5);
    return {...spec,latency_ms,top5,label:top5[0].label,confidence:top5[0].confidence};
  } finally { await session.release(); }
}
self.onmessage=async event=>{
  try {
    if(!metadata||!labels) [metadata,labels]=await Promise.all([json('models/metadata.json'),json('models/labels.json')]);
    if(metadata.length!==2||labels.length!==1000)throw Error('Model metadata is incomplete');
    const input=new Float32Array(event.data.buffer);
    if(input.length!==3*224*224)throw Error('Incorrect image tensor');
    const models=[];
    // Sequential sessions limit peak memory on phones.
    for(const spec of metadata)models.push(await infer(spec,input));
    postMessage({type:'result',models});
  } catch(e) { postMessage({type:'error',message:e.message||String(e)}); }
};
