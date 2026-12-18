import os
import sys

import cv2
import gradio as gr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from run_pipeline import run_pipeline, overlay_rgb


def process(image):
    if image is None:
        raise gr.Error("Upload an image first.")
    result = run_pipeline(image)
    gallery = []
    for name, img in result["stages"].items():
        gallery.append((cv2.cvtColor(img, cv2.COLOR_GRAY2RGB), name))
    gallery.append((overlay_rgb(result["stages"]["input"], result["mask"]), "overlay"))
    m = result["measurement"]
    summary = f"Cracked area: {m['area_ratio_percent']:.2f} %"
    details = dict(m)
    details["timings_s"] = {k: round(v, 4) for k, v in result["timings"].items()}
    details["preparation_time_s"] = result["preparation_time"]
    details["measurement_time_s"] = result["measurement_time"]
    details["total_time_s"] = round(result["total_time"], 4)
    return gallery, summary, details


def build_demo():
    return gr.Interface(
        fn=process,
        inputs=gr.Image(label="Concrete image", type="numpy"),
        outputs=[
            gr.Gallery(label="Pipeline stages", columns=3),
            gr.Label(label="Result"),
            gr.JSON(label="Measurements and timings"),
        ],
        title="Concrete Crack Segmentation",
        description="Applies the saved final classical pipeline. Educational aid only; not a structural safety decision.",
        flagging_mode="never",
    )


if __name__ == "__main__":
    build_demo().launch()
