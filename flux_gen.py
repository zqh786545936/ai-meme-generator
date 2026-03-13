import torch
from diffusers import FluxPipeline
from PIL import Image
import os
import uuid

# Check for CUDA availability
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

# Global variable to hold the pipeline (loaded lazily)
pipe = None

def load_flux_model():
    global pipe
    if pipe is None:
        print("Loading Flux.1-schnell model...")
        try:
            # Using Flux.1-schnell for faster generation (distilled version)
            # You can switch to "black-forest-labs/FLUX.1-dev" for higher quality
            model_id = "black-forest-labs/FLUX.1-schnell"
            pipe = FluxPipeline.from_pretrained(
                model_id, 
                torch_dtype=dtype
            )
            pipe.enable_model_cpu_offload() # Saves VRAM
            # pipe.to(device) # If enough VRAM, use this instead of offload
            print("Flux.1 model loaded successfully.")
        except Exception as e:
            print(f"Error loading Flux.1 model: {e}")
            raise e

def generate_static_meme(prompt: str, style: str, output_dir: str = "static"):
    """
    Generates a static meme using Flux.1 based on the prompt and style.
    """
    load_flux_model()
    
    # Enhance prompt based on style
    enhanced_prompt = f"{prompt}, {style} style, high quality, expressive face, meme art"
    if "q_cartoon" in style:
        enhanced_prompt += ", chibi, cute, cartoon, simple background"
    elif "hand_drawn" in style:
        enhanced_prompt += ", sketch, pencil drawing, rough lines"
    elif "3d_cute" in style:
        enhanced_prompt += ", 3d render, blender style, cute, clay texture"
    
    print(f"Generating image with prompt: {enhanced_prompt}")
    
    # Generate image
    # num_inference_steps=4 is enough for Flux.1-schnell
    image = pipe(
        enhanced_prompt,
        guidance_scale=0.0, # Flux.1-schnell doesn't use guidance scale
        num_inference_steps=4,
        max_sequence_length=256,
        generator=torch.Generator("cpu").manual_seed(0)
    ).images[0]
    
    # Save image
    filename = f"flux_{uuid.uuid4()}.png"
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    image.save(filepath)
    
    return filename, filepath
