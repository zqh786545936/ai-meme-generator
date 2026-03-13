from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import Response, FileResponse
from fastapi.staticfiles import StaticFiles
import uvicorn
from typing import Optional
from rembg import remove
from PIL import Image, ImageDraw, ImageFont
import io
import os
import uuid

# Import new generator modules
try:
    from flux_gen import generate_static_meme
except ImportError:
    print("Warning: flux_gen module not found or dependencies missing. Flux generation will fail.")
    generate_static_meme = None

try:
    from animate_gen import generate_animated_meme
except ImportError:
    print("Warning: animate_gen module not found or dependencies missing. Animation generation will fail.")
    generate_animated_meme = None

app = FastAPI()

# Mount static directory to serve generated memes
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def read_root():
    return {"message": "AI Meme Generator Service is running"}

@app.post("/remove-bg")
async def remove_bg(file: UploadFile = File(...)):
    try:
        input_image = await file.read()
        output_image = remove(input_image)
        
        # Return bytes directly
        return Response(content=output_image, media_type="image/png")
    except Exception as e:
        print(f"Error in remove_bg: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/generate-meme")
async def generate_meme(
    text: str = Form(...),
    style: str = Form(...),
    image: Optional[UploadFile] = File(None)
):
    try:
        if generate_static_meme:
            # Use Flux.1 if available
            filename, filepath = generate_static_meme(text, style)
            return {
                "text": text,
                "style": style,
                "status": "success",
                "image_url": f"http://localhost:8000/static/{filename}"
            }
        else:
            # Fallback to mock generation logic
            if image:
                content = await image.read()
                img = Image.open(io.BytesIO(content)).convert("RGBA")
            else:
                img = Image.new('RGB', (500, 500), color = (255, 255, 255))
            
            # Resize logic for low-res adaptation
            if "wechat" in style.lower() or "qq" in style.lower():
                img.thumbnail((240, 240))
            
            d = ImageDraw.Draw(img)
            
            # Simple text overlay to simulate generation
            try:
                # Try to load a font, fallback to default
                font = ImageFont.truetype("/System/Library/Fonts/MarkerFelt.ttc", 40)
            except:
                font = ImageFont.load_default()
                
            d.text((10, 10), f"Style: {style}", fill=(0, 0, 0), font=font)
            d.text((10, 100), text, fill=(255, 0, 0), font=font)
            
            filename = f"generated_{uuid.uuid4()}.png"
            filepath = os.path.join("static", filename)
            img.save(filepath)
            
            return {
                "text": text,
                "style": style,
                "status": "success",
                "image_url": f"http://localhost:8000/static/{filename}"
            }
    except Exception as e:
        print(f"Error in generate_meme: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/animate")
async def animate_meme(image: UploadFile = File(...), action: str = Form(...)):
    try:
        content = await image.read()
        
        # Save temp file for animate_gen to read
        temp_filename = f"temp_{uuid.uuid4()}.png"
        temp_filepath = os.path.join("static", temp_filename)
        with open(temp_filepath, "wb") as f:
            f.write(content)
            
        if generate_animated_meme:
            # Use AnimateLCM if available
            filename, filepath = generate_animated_meme(temp_filepath, action)
            # Cleanup temp file
            os.remove(temp_filepath)
            
            return {"url": f"http://localhost:8000/static/{filename}"}
        else:
            # Fallback to mock
            img = Image.open(io.BytesIO(content))
            
            frames = []
            # Create a simple "shake" effect by rotating
            for i in range(5):
                frame = img.rotate(i * 5)
                frames.append(frame)
            for i in range(5):
                frame = img.rotate((5-i) * 5)
                frames.append(frame)
                
            filename = f"animated_{uuid.uuid4()}.gif"
            filepath = os.path.join("static", filename)
            frames[0].save(filepath, save_all=True, append_images=frames[1:], duration=100, loop=0)
            
            return {"url": f"http://localhost:8000/static/{filename}"}
    except Exception as e:
        print(f"Error in animate_meme: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
