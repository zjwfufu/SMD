"""Sample with an exported student denoiser, including H3."""
import argparse,json,sys
from pathlib import Path
import torch
from safetensors.torch import load_file
from smd.configs.reference import load_experiment
from smd.methods.simplified_distill.policy import SegmentPolicy
from smd.methods.simplified_distill.causal import CausalSegmentPolicy
from smd.methods.simplified_distill.basis import create_basis
from smd.networks.io_contract import NetworkIOAdapter
from smd.utils import instantiate
from smd.trainer import Trainer


def apply_sampling_metadata(config, directory):
    """Use the exported student's schedule and causal protocol for inference."""
    path=directory/'sampling.json'
    if not path.exists():path=directory/'bundle.json'
    metadata=json.loads(path.read_text())
    sampler=metadata['sampler']
    for name in ('student_sample_steps','final_step_size_scale','embedded_guidance_scale','input_shape'):
        if name in sampler:setattr(config,name,sampler[name])
    if 'sigma_grid' in sampler:config.sample_t_cfg.t_list=sampler['sigma_grid']
    schedule=metadata.get('noise_scheduler',{})
    dynamic=bool(schedule.get('dynamic_shift',config.dynamic_shift))
    config.dynamic_shift=dynamic
    if dynamic:
        for name in ('base_shift','max_shift','base_seq_len','max_seq_len'):
            if name in schedule:setattr(config,'dynamic_shift_'+name,schedule[name])
        if 'time_shift_type' in schedule:config.time_shift_type=schedule['time_shift_type']
        if 'empirical_steps' in schedule:config.dynamic_shift_empirical_steps=int(schedule['empirical_steps'])
    elif 'shift' in schedule:
        config.net.shift=float(schedule['shift'])
        config.sample_t_cfg.shift=float(schedule['shift'])
    if sampler['type']=='causal_wan_chunked_student':
        if sampler.get('protocol_version')!=1:raise ValueError('Unsupported causal sampling protocol')
        for name in ('transition_type','renoise_mode','cache_noise'):
            setattr(config,'causal_'+name,sampler[name])
        for name in ('chunk_size','total_num_frames','use_wan_official_sinusoidal'):
            config.net[name]=sampler[name]
    return metadata


def load_denoiser(module, directory, skip_prefixes=()):
    index_path=directory/'diffusion_pytorch_model.safetensors.index.json'
    if index_path.exists():index=json.loads(index_path.read_text())
    else:
        from smd.inference.tensors import TensorReader
        filename='weights.safetensors'
        if not (directory/filename).exists():raise ValueError('No full student weights; export and fuse the student adapter first')
        reader=TensorReader(directory/filename)
        index={'weight_map':{name:filename for name in reader.keys()}}
    expected={key for key in module.state_dict() if not any(key.startswith(prefix) for prefix in skip_prefixes)};supplied=set(index['weight_map'])
    if expected!=supplied:
        raise ValueError(f'Weight namespace mismatch: missing={sorted(expected-supplied)[:12]}, unexpected={sorted(supplied-expected)[:12]}')
    for filename in dict.fromkeys(index['weight_map'].values()):
        if Path(filename).name!=filename:raise ValueError('Invalid shard filename')
        state=load_file(directory/filename,device='cpu')
        correct={k for k,v in index['weight_map'].items() if v==filename}
        if set(state)!=correct:raise ValueError(f'Shard/index mismatch: {filename}')
        result=module.load_state_dict(state,strict=False)
        if result.unexpected_keys:raise ValueError(result.unexpected_keys)


from smd.inference.media import decode_3d, save_media


def save_decoded_media(net, decoded, output):
    if net.network_family=='qwen_image_21' and decoded is not None:
        # Preserve native BF16 normalization and rounding before PNG conversion.
        net.conditioning.pipeline.image_processor.postprocess(decoded,output_type='pil')[0].save(output/'sample.png')
    else:
        save_media(decoded,output)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('experiment');p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--prompt')
    p.add_argument('--seed',type=int,default=42);p.add_argument('--reduced-geometry',action='store_true')
    p.add_argument('--decode-resolution',type=int);p.add_argument('--render-size',type=int,default=256)
    p.add_argument('--dataset-case-index',type=int,help='Fixed source case from the experiment dataset or condition cache')
    p.add_argument('--dataset-route',help='Optional route for a routed prompt dataset')
    p.add_argument('--source-image',type=Path,action='append',help='Ordered Qwen21 editing reference;repeat for multiple images')
    p.add_argument('--aspect-ratio',help='Qwen21 target width:height ratio')
    p.add_argument('--ratio-follow',help='Qwen21 native source framing reference,e.g. <image1>')
    p.add_argument('--output-resolution',type=int,help='Qwen21 native conditioning resolution')
    p.add_argument('--condition-cache',type=Path,help='H3 production condition dataset; defaults to the bundled examples')
    p.add_argument('--base',type=Path,help='Local snapshot for H3, MOSS-Image or Qwen-Image-2.1')
    p.add_argument('--transformer-base',type=Path,help='H3 local snapshot containing transformer or transformer_ref')
    p.add_argument('--ff-chunk-size',type=int,default=1024,help='H3 inference FF chunk size')
    p.add_argument('--qk-norm-chunk-size',type=int,default=2048,help='H3 inference Q/K norm chunk size')
    p.add_argument('--n-gpus','--n_gpus',type=int,help='H3 GPU count: default 1 with python, or the existing torchrun world size')
    args=p.parse_args()
    qwen_options=(args.source_image,args.aspect_ratio,args.ratio_follow,args.output_resolution)
    if any(value is not None for value in qwen_options) and args.experiment!='qwen_image_21':
        p.error('--source-image, --aspect-ratio, --ratio-follow and --output-resolution require qwen_image_21')
    if args.output_resolution is not None and args.output_resolution<=0:p.error('--output-resolution must be positive')
    if args.source_image and args.prompt is None:p.error('Qwen21 editing requires an explicit --prompt')
    if args.dataset_case_index is not None and any(value is not None for value in (args.source_image,args.aspect_ratio,args.ratio_follow)):
        p.error('Choose either a dataset case or explicit Qwen21 source/framing options')
    if args.aspect_ratio and args.ratio_follow:p.error('Choose either --aspect-ratio or --ratio-follow')
    if args.ratio_follow and not args.source_image:p.error('--ratio-follow requires --source-image')
    if args.reduced_geometry and args.output_resolution not in (None,256):
        p.error('--reduced-geometry conflicts with the requested output resolution')
    if args.experiment.startswith('h3_'):
        from smd.inference.h3 import launch_if_needed, run
        try:
            if launch_if_needed(args):return
        except ValueError as error:
            p.error(str(error))
        return run(args)
    if args.n_gpus is not None:p.error('--n-gpus is an H3-only option')
    native_image = args.experiment in {'moss_image', 'qwen_image_21'}
    if args.transformer_base is not None or (args.base is not None and not native_image):
        p.error('--transformer-base requires H3; --base requires H3, MOSS-Image or Qwen-Image-2.1')
    if args.condition_cache is not None:
        p.error('--condition-cache is supported for H3 only')
    experiment_config=load_experiment(args.experiment);cfg=experiment_config.model
    if args.prompt is None:args.prompt='A red kite flying over a green field.'
    if args.dataset_case_index is None and args.experiment in {'qwen_image_edit','hunyuan3d_shape','trellis2_shape','trellis2_texture'}:
        args.dataset_case_index=0
    dataset_data=None;input_manifest=None
    if args.dataset_case_index is not None:
        from smd.inference.dataset_cases import select_case, save_input
        dataset_data,input_manifest=select_case(experiment_config,args.experiment,args.dataset_case_index,args.dataset_route)
        args.output.mkdir(parents=True,exist_ok=True)
        save_input(dataset_data,input_manifest,args.output)
        (args.output/'input_case.json').write_text(json.dumps(input_manifest,ensure_ascii=False,indent=2))
    elif args.dataset_route is not None:
        p.error('--dataset-route requires --dataset-case-index')
    elif args.experiment=='qwen_image_21':
        from PIL import Image
        from smd.datasets.qwen_image_21 import make_inference_batch
        from smd.inference.dataset_cases import checksum as source_checksum, save_input
        images=[];sources=[]
        for path in args.source_image or []:
            with Image.open(path) as image:images.append(image.copy())
            sources.append({'name':path.name,'sha256':source_checksum(path)})
        resolution=256 if args.reduced_geometry else args.output_resolution
        dataset_data=make_inference_batch(args.prompt,images,wh_ratio=args.aspect_ratio,
            ratio_follow=args.ratio_follow,output_resolution=resolution)
        input_manifest={'source':'user_supplied','prompt_origin':'user_supplied','prompt':args.prompt,
                        'source_images':sources,'native_framing':dataset_data['native_framing']}
        args.output.mkdir(parents=True,exist_ok=True)
        save_input(dataset_data,input_manifest,args.output)
        (args.output/'input_case.json').write_text(json.dumps(input_manifest,ensure_ascii=False,indent=2))
    metadata=apply_sampling_metadata(cfg,args.weights)
    if metadata['network_family'] in {'moss_image','qwen_image_21'}:
        cfg.net.model_id=metadata['model_id']
        cfg.net.model_revision=metadata['model_revision']
        if args.base is not None:cfg.net.model_id=str(args.base)
    if metadata['network_family']=='moss_image':
        cfg.precision=metadata['noise_scheduler']['state_precision']
    if metadata['network_family']=='qwen_image_21':
        cfg.net.local_files_only=args.base is not None
        if args.output_resolution is not None:cfg.net.conditioning_resolution=args.output_resolution
        if args.reduced_geometry:cfg.net.conditioning_resolution=256
    cfg.device='cuda';device=torch.device('cuda');dtype=getattr(torch,cfg.precision)
    torch.manual_seed(args.seed)
    family=cfg.net._target_.split('.')[2]
    adapter_config = None
    if native_image and (args.weights/'adapter_config.json').is_file():
        from smd.inference.image_adapters import read_adapter_config
        adapter_config = read_adapter_config(args.weights, metadata)
    cfg.net.use_lora=adapter_config is not None
    if family not in {'Hunyuan3DShape','Trellis2'}:
        cfg.net.load_pretrained=adapter_config is not None
    if adapter_config:
        cfg.net.lora_rank=adapter_config['r']
        cfg.net.lora_alpha=adapter_config['lora_alpha']
        cfg.net.disable_grad_ckpt=True
        net=instantiate(cfg.net)
        net.attach_lora()
    else:
        net=instantiate(cfg.net).to(dtype=dtype)
    if net.network_family!=metadata['network_family']:raise ValueError('Model and weight package families differ')
    if adapter_config is None:
        denoiser_directory=args.weights/'transformer' if (args.weights/'transformer').is_dir() else args.weights
        load_denoiser(net.get_inference_module(),denoiser_directory, net.bundle_skip_prefixes)
    if hasattr(net,'init_preprocessors'):net.init_preprocessors()
    net.to(device=device,dtype=dtype)
    for name in ['text_encoder','vae','image_encoder']:
        value=getattr(net,name,None)
        if value is not None and hasattr(value,'to'):value.to(device=device,dtype=dtype)
    if adapter_config:
        from smd.inference.image_adapters import load_student_adapter
        load_student_adapter(net.transformer, args.weights, metadata, adapter_config)
    net.eval().requires_grad_(False)
    if args.reduced_geometry:
        if net.network_family=='wan':cfg.input_shape=[16,3,16,16]
        elif net.network_family in {'flux','qwen_image','qwen_image_edit','sd35medium'}:cfg.input_shape=[16,16,16]
        elif net.network_family in {'flux2','lens'}:cfg.input_shape=[128,16,16]
        elif net.network_family=='moss_image':cfg.input_shape=[128,16,16]
        elif net.network_family=='qwen_image_21':cfg.input_shape=[64,16,16]
    causal=args.experiment.endswith('causal')
    if causal:net.total_num_frames=cfg.input_shape[1]
    adapter=NetworkIOAdapter.from_model(net)
    if dataset_data is not None:
        data=dataset_data
    else:data={'condition':[args.prompt],'neg_condition':[cfg.neg_prompt or '']}
    if net.network_family=='qwen_image_21' and (args.reduced_geometry or args.output_resolution is not None):
        data['output_resolution']=256 if args.reduced_geometry else args.output_resolution
    # Reuse the actual training preprocessing contract for text, edit images and 3D conditions.
    runtime=type('InferenceRuntime',(),{'net':net,'config':cfg,'device':device,'precision':dtype,
                  'precision_amp_enc':getattr(torch,cfg.precision_amp_enc) if cfg.precision_amp_enc else None,'input_shape':cfg.input_shape})()
    data=Trainer.preprocess_data(object.__new__(Trainer),runtime,data)
    condition=adapter.pack_condition(data['condition'],data)
    input_shape=adapter.input_shape_from_data(data,default_input_shape=list(cfg.input_shape))
    edit_conditioning = None
    if net.network_family == 'qwen_image_edit':
        edit_conditioning = {'source_latent_shape': list(data['source_latents'].shape),
                             'condition_tokens': int(data['condition'][1].sum().item()),
                             'noise_shape': [1, *input_shape]}
    elif net.network_family == 'qwen_image_21':
        edit_conditioning = {'source_latent_shapes': [list(value.shape) for value in condition['source_latents']],
                             'condition_tokens': int(condition['cond'][0].shape[1]),
                             'noise_shape': [1, *input_shape], 'rgba_output': True}
    policy_type=CausalSegmentPolicy if causal else SegmentPolicy
    generator=torch.Generator(device=device).manual_seed(args.seed)
    if net.network_family=='trellis2':
        from smd.methods.simplified_distill.sparse import SparseSegmentPolicy
        policy_type=SparseSegmentPolicy
        noise=data['real'].replace(torch.randn(data['real'].feats.shape,device=device,dtype=dtype,generator=generator))
    else:noise=torch.randn(1,*input_shape,device=device,dtype=dtype,generator=generator)
    policy=policy_type(net,None,None,create_basis(cfg),cfg,device,dtype)
    with torch.no_grad():
        latent=policy.sample_student(noise,condition,net,generator=generator) if causal else policy.sample_student(noise,condition,net)
        values=latent.feats if hasattr(latent,'feats') else latent
        if not torch.isfinite(values).all():raise RuntimeError('Non-finite inference output')
        net.get_inference_module().to(device='cpu')
        torch.cuda.empty_cache()
        decoded=decode_3d(net,latent,data,resolution=args.decode_resolution,render_size=args.render_size) if net.network_family in {'trellis2','hunyuan3d_shape'} else net.vae.decode(latent)
        if net.network_family=='qwen_image_21' and (not isinstance(decoded,torch.Tensor) or decoded.ndim!=4 or decoded.shape[1]!=4):
            raise RuntimeError('Qwen21 decoding must preserve BCHW RGBA output')
        panels=decoded.values() if isinstance(decoded,dict) else [decoded]
        if not all(torch.isfinite(value).all() for value in panels):raise RuntimeError('Non-finite decoded output')
    args.output.mkdir(parents=True,exist_ok=True)
    save_decoded_media(net,decoded,args.output)
    torch.save({'latent':values.cpu(),'decoded':{k:v.cpu() for k,v in decoded.items()} if isinstance(decoded,dict) else decoded.cpu()},args.output/'sample.pt')
    (args.output/'inference.json').write_text(json.dumps({'experiment':args.experiment,'seed':args.seed,'shape':list(values.shape),'decoded':decoded is not None,'finite':True,'sampler':metadata['sampler'],'reduced_geometry':args.reduced_geometry,'input':input_manifest,'edit_conditioning':edit_conditioning},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
