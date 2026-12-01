import argparse,json
import uvicorn
from .app import create_app

def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',required=True); p.add_argument('--corpus',required=True); p.add_argument('--port',type=int,default=8794); a=p.parse_args()
    with open(a.config) as f: config=json.load(f)
    uvicorn.run(create_app(a.corpus,config),host='127.0.0.1',port=a.port,access_log=False)
if __name__=='__main__': main()
