// Client-side preprocessing uses the same ImageNet normalization and center crop.
// Browser image decoding and high-quality resizing can differ slightly from Pillow.
async function imageTensor(file){
  const url=URL.createObjectURL(file);
  try {
    const img=new Image();img.src=url;await img.decode();
    const w=img.naturalWidth,h=img.naturalHeight;
    if(!w||!h)throw Error('Could not decode this image');
    if(w*h>30000000)throw Error('Image is too large. Select a smaller photo.');
    const short=235,size=224,scale=short/Math.min(w,h);
    const rw=Math.floor(w*scale),rh=Math.floor(h*scale);
    // torchvision center crop uses round-half-to-even.
    const center=n=>{const v=(n-size)/2;return Math.floor(v)%2===0&&v%1===0.5?Math.floor(v):Math.round(v)};
    const c=document.createElement('canvas');c.width=size;c.height=size;
    const ctx=c.getContext('2d',{willReadFrequently:true});
    ctx.imageSmoothingEnabled=true;ctx.imageSmoothingQuality='high';
    ctx.fillStyle='black';ctx.fillRect(0,0,size,size);
    ctx.drawImage(img,-center(rw),-center(rh),rw,rh);
    const data=ctx.getImageData(0,0,size,size).data;
    const out=new Float32Array(3*size*size),mean=[.485,.456,.406],std=[.229,.224,.225];
    for(let i=0;i<size*size;i++)for(let ch=0;ch<3;ch++)out[ch*size*size+i]=(data[4*i+ch]/255-mean[ch])/std[ch];
    c.width=c.height=1;
    return out;
  } finally {URL.revokeObjectURL(url);}
}
export async function compareInBrowser(file,onProgress){
  if(typeof WebAssembly==='undefined'||typeof Worker==='undefined')throw Error('Use a recent Chrome, Safari, Edge or Firefox browser');
  onProgress('Preparing the image on this device…');
  const tensor=await imageTensor(file);
  return new Promise((resolve,reject)=>{
    const worker=new Worker(new URL('./inference-worker.js',import.meta.url),{type:'module'});
    const timeout=setTimeout(()=>finish(new Error('Model loading timed out. Try again on Wi-Fi.')),300000);
    function finish(error,result){clearTimeout(timeout);worker.terminate();error?reject(error):resolve(result);}
    worker.onmessage=event=>{
      const data=event.data;
      if(data.type==='progress')onProgress(data.message);
      else if(data.type==='result')finish(null,data);
      else if(data.type==='error')finish(new Error(data.message));
    };
    worker.onerror=e=>finish(new Error(e.message||'Could not start the browser AI engine'));
    worker.postMessage({buffer:tensor.buffer},[tensor.buffer]);
  });
}
