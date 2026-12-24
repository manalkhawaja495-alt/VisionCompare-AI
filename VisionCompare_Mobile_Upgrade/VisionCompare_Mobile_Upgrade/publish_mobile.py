"""Upload the tested browser-only demo to the existing public Static Space."""
from argparse import ArgumentParser
from pathlib import Path
from huggingface_hub import HfApi
import json
ROOT=Path(__file__).resolve().parent
SITE=ROOT/'site'
REPO='manal-mk/visioncompare-ai'
def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--confirm-public', action='store_true')
    args=p.parse_args()
    if not args.confirm_public:
        p.error('Add --confirm-public to upload the browser demo to the existing public Space.')
    files=['README.md','index.html','app.js','browser-inference.js','inference-worker.js','benchmark.json',
           'models/swiftformer.onnx','models/repvit.onnx','models/labels.json','models/metadata.json',
           'vendor/ort.wasm.min.mjs','vendor/ort-wasm-simd-threaded.wasm','vendor/ort-wasm-simd-threaded.mjs']
    missing=[p for p in files if not (SITE/p).is_file()]
    if missing: raise SystemExit('Missing files; extract the entire upgrade ZIP first: '+', '.join(missing))
    api=HfApi()
    owner=api.whoami()['name']
    if owner!='manal-mk': raise SystemExit('Please log in to the Hugging Face account manal-mk, not '+owner+'.')
    info=api.space_info(repo_id=REPO)
    if info.sdk!='static':raise SystemExit('Target is not a Static Space. No files uploaded.')
    if info.private:raise SystemExit('Target is private. No files uploaded; make it public first if you want to share it.')
    print('Uploading static website and both real ONNX models. Your existing Python project is unchanged.',flush=True)
    result=api.upload_folder(repo_id=REPO,repo_type='space',folder_path=SITE,
                            commit_message='Run VisionCompare AI directly in the browser')
    print('Upload successful:',result.commit_url,flush=True)
    print('Open https://huggingface.co/spaces/'+REPO,flush=True)
    print('After the Space refreshes, test a sample with the Codespace stopped.',flush=True)
if __name__=='__main__':main()
