"""python -m tools.web_ingest {validate,prepare,import} --help"""
import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path
from .bundle import FLAGS,H,J,require,validate_bundle
from .adapter import CHECKS,REVIEW_VERSION,prepare_bundle


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    for command in ('validate','prepare','import'):
        p=sub.add_parser(command);p.add_argument('bundle',type=Path)
        if command!='validate':p.add_argument('--output',type=Path,required=True)
        if command=='import':
            p.add_argument('--base-release',type=Path,required=True);p.add_argument('--base-graph',type=Path,required=True)
            p.add_argument('--reviews',type=Path,required=True)
    args=parser.parse_args(argv)
    try:
        if args.command=='import':
            from .release import import_bundle
            report=import_bundle(args.bundle,args.base_release,args.base_graph,args.reviews,args.output)
        else:
            b=validate_bundle(args.bundle)
            report={'valid':True,'batch_manifest_sha256':b.manifest_sha256,'sources':len(b.sources),'evidence':len(b.evidence),'claims':len(b.claims)}
            if args.command=='prepare':
                out=args.output.absolute();require(not out.exists() and not out.is_symlink(), 'output already exists')
                require(not out.resolve().is_relative_to(b.root) and not b.root.is_relative_to(out.resolve()), 'output overlaps bundle')
                packets=prepare_bundle(b);out.parent.mkdir(parents=True,exist_ok=True)
                work=Path(tempfile.mkdtemp(prefix='.web-packets-',dir=out.parent));reserved=False
                try:
                    (work/'packets.jsonl').write_bytes(b''.join(J(p)+b'\n' for p in packets))
                    templates=[{'schema_version':REVIEW_VERSION,'memory_id':p['candidate']['id'],'packet_sha256':p['packet_sha256'],'candidate_sha256':H(J(p['candidate'])),'verdict':'uncertain','reason':'검토 전 템플릿: 실제 독립 검토 후 작성','reviewer':{'model':None,'revision':None,'context_id':None,'reviewed_at':None,'independent_of_extractor':False},'checks':dict.fromkeys(CHECKS,False),**FLAGS} for p in packets]
                    (work/'review-template.jsonl').write_bytes(b''.join(J(r)+b'\n' for r in templates))
                    (work/'manifest.json').write_bytes(J({'schema_version':'rcp-web-packet-batch/1','batch_manifest_sha256':b.manifest_sha256,'packets':len(packets),'outputs':{p.name:H(p.read_bytes()) for p in work.iterdir()}})+b'\n')
                    for p in work.iterdir():p.chmod(0o600)
                    out.mkdir(mode=0o700);reserved=True;os.replace(work,out)
                finally:
                    if work.exists():shutil.rmtree(work)
                    if reserved and out.exists() and not any(out.iterdir()):out.rmdir()
                report.update(packets=len(packets),output=str(out))
        print(json.dumps(report,ensure_ascii=False,indent=2));return 0
    except (ValueError,OSError,KeyError,TypeError) as exc:
        print(json.dumps({'valid':False,'error':str(exc)},ensure_ascii=False));return 2


if __name__=='__main__':raise SystemExit(main())
