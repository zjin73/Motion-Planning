import argparse
import json
from . import GenerativePlanner, PlanResult, load_demo, train_model, available_weights
from .io import read


def main():
    parser=argparse.ArgumentParser(description='7-DOF multi-Panda generative trajectory planner')
    sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('weights',help='Show default/locally trained checkpoint paths')
    for command in ('replay','render'):
        p=sub.add_parser(command)
        p.add_argument('--backend',choices=['pybullet','mujoco'],default='pybullet')
        p.add_argument('--out',default=f'outputs/{command}')
        p.add_argument('--frames',type=int,default=31)
        p.add_argument('--width',type=int,default=1050)
        if command=='replay':p.add_argument('--case',default='trial_001')
        else:p.add_argument('result_dir')
    p=sub.add_parser('plan',help='Plan from a simple JSON request')
    p.add_argument('request');p.add_argument('--out',default='outputs/plan');p.add_argument('--weights',default='default')
    p=sub.add_parser('train')
    p.add_argument('--dataset');p.add_argument('--out',default='weights/retrained')
    p.add_argument('--steps',type=int,default=4000);p.add_argument('--batch',type=int,default=64)
    p.add_argument('--device',default='cpu');p.add_argument('--resume',action='store_true')
    p.add_argument('--initialize-from');p.add_argument('--lr',type=float,default=3e-4)
    p=sub.add_parser('simulate');p.add_argument('result_dir');p.add_argument('--backend',choices=['pybullet','mujoco'],default='pybullet')
    p.add_argument('--out',default='outputs/simulation')
    args=parser.parse_args()
    try:
        if args.command=='weights':print(json.dumps(available_weights(),indent=2));return
        if args.command in ('replay','render'):
            result=load_demo(args.case) if args.command=='replay' else PlanResult.load(args.result_dir)
            print(result.visualize(args.backend,args.out,frames=args.frames,width=args.width));return
        if args.command=='simulate':
            print(PlanResult.load(args.result_dir).simulate(args.backend,args.out));return
        if args.command=='train':
            print(train_model(dataset=args.dataset,output_dir=args.out,steps=args.steps,batch_size=args.batch,
                  device=args.device,resume=args.resume,initialize_from=args.initialize_from,learning_rate=args.lr));return
        request=read(args.request)
        planner=GenerativePlanner(arms=request.get('arms',1),bases=request.get('bases'),weights=args.weights,
                   duration=request.get('duration',10),samples=request.get('samples',12),payloads=request.get('payloads'),seed=request.get('seed',20261001))
        result=planner.plan(request['start'],request['goal'],request.get('obstacles'),log_dir=str(args.out)+'_trace')
        print(result.save(args.out));print('success:',result.success)
        if not result.success:parser.exit(3,'Optimization did not produce a feasible plan; diagnostic trajectory retained.\n')
    except (ValueError,RuntimeError,FileNotFoundError,FileExistsError,ImportError) as error:
        parser.exit(2,f'{error}\n')


if __name__=='__main__':main()
