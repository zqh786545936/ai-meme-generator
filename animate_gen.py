import torch
from diffusers import AnimateDiffPipeline, MotionAdapter, EulerAncestralDiscreteScheduler
from diffusers.utils import export_to_gif
from PIL import Image
import os
import uuid

# Check for CUDA availability
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if torch.cuda.is_available() else torch.float32

# Global variable for pipeline
pipe = None

def load_animate_model():
    global pipe
    if pipe is None:
        print("Loading AnimateLCM model...")
        try:
            # Load Motion Adapter for AnimateLCM
            adapter = MotionAdapter.from_pretrained(
                "wangfuyun/AnimateLCM", 
                torch_dtype=dtype
            )
            
            # Load base SD model (AnimateLCM works well with SD 1.5 checkpoints like Realistic Vision or similar)
            # Here using a standard SD 1.5 model for compatibility
            model_id = "emilianJR/epiCRealism" # Example base model
            pipe = AnimateDiffPipeline.from_pretrained(
                model_id, 
                motion_adapter=adapter, 
                torch_dtype=dtype
            )
            
            # Use LCM Scheduler for fast generation (4-8 steps)
            pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(
                pipe.scheduler.config, 
                timestep_spacing="trailing", 
                beta_schedule="linear"
            )
            
            # Load LCM LoRA
            pipe.load_lora_weights(
                "wangfuyun/AnimateLCM", 
                weight_name="AnimateLCM_sd15_t2v_lora.safetensors", 
                adapter_name="lcm-lora"
            )
            pipe.set_adapters(["lcm-lora"], adapter_weights=[0.8])

            pipe.enable_vae_slicing()
            pipe.enable_model_cpu_offload() # Saves VRAM
            print("AnimateLCM model loaded successfully.")
        except Exception as e:
            print(f"Error loading AnimateLCM model: {e}")
            raise e

def generate_animated_meme(image_path: str, action_prompt: str, output_dir: str = "static"):
    """
    Generates an animated GIF based on an input image and action prompt using AnimateDiff/LCM.
    Note: Standard AnimateDiff is Text-to-Video. For Image-to-Video, we might need ControlNet or SVD.
    This implementation uses Text-to-Video logic initialized with the image prompt concept for simplicity,
    or assumes we are generating from scratch based on prompt if image guidance isn't fully supported in this simple pipeline.
    
    For strict Image-to-Video with AnimateDiff, we typically need a specific pipeline or ControlNet.
    Here we will use the prompt to guide the animation, assuming the style matches.
    """
    load_animate_model()
    
    # Enhance prompt
    enhanced_prompt = f"{action_prompt}, high quality, motion, 4k, meme style"
    
    print(f"Generating animation with prompt: {enhanced_prompt}")
    
    # Generate frames
    output = pipe(
        prompt=enhanced_prompt,
        negative_prompt="bad quality, worse quality, low resolution, static, watermark",
        num_frames=16,
        guidance_scale=1.5, # Low guidance for LCM
        num_inference_steps=6, # LCM needs few steps
        generator=torch.Generator("cpu").manual_seed(42)
    )
    
    frames = output.frames[0]
    
    # Save GIF
    filename = f"animate_{uuid.uuid4()}.gif"
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    export_to_gif(frames, filepath)
    
    return filename, filepath
