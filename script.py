
import os
import argparse
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# ---------------- Enhancement Functions ----------------
def gamma_correction(img, gamma=0.6, c=1.0):
    """Power-law (gamma) transformation"""
    table = np.array([((i / 255.0) ** gamma) * 255 * c for i in range(256)]).astype("uint8")
    return cv2.LUT(img, table)

def contrast_stretch(img, r1=60, s1=10, r2=180, s2=245):
    """Piecewise linear contrast stretching"""
    img_f = img.astype(np.float32)
    out = np.zeros_like(img_f)
    out[img_f <= r1] = (s1 / r1) * img_f[img_f <= r1]
    mid = (img_f > r1) & (img_f <= r2)
    out[mid] = ((s2 - s1) / (r2 - r1)) * (img_f[mid] - r1) + s1
    out[img_f > r2] = ((255 - s2) / (255 - r2)) * (img_f[img_f > r2] - r2) + s2
    return np.clip(out, 0, 255).astype("uint8")

# ---------------- Process Function ----------------
def process_image(path, method="hist_eq", gamma=0.6, outdir="results"):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not open {path}")

    if method == "hist_eq":
        enhanced = cv2.equalizeHist(img)
        method_name = "Histogram Equalization"
    elif method == "gamma":
        enhanced = gamma_correction(img, gamma=gamma)
        method_name = f"Gamma Correction (γ={gamma})"
    elif method == "gamma_contrast":
        enhanced = contrast_stretch(gamma_correction(img, gamma=gamma))
        method_name = f"Gamma + Contrast (γ={gamma})"
    else:
        raise ValueError("Invalid method")

    os.makedirs(outdir, exist_ok=True)
    base = Path(path).stem
    out_img = os.path.join(outdir, f"{base}_{method}.png")
    cv2.imwrite(out_img, enhanced)

    # Save PDF + Show Figure
    pdf_path = os.path.join(outdir, f"{base}_{method}_report.pdf")
    with PdfPages(pdf_path) as pdf:
        fig, axs = plt.subplots(2, 2, figsize=(10, 8))
        fig.suptitle(method_name, fontsize=14, weight="bold")

        # Original
        axs[0,0].imshow(img, cmap="gray")
        axs[0,0].set_title("Original Image")
        axs[0,0].axis("off")
        axs[0,1].hist(img.ravel(), bins=256, range=(0,255))
        axs[0,1].set_title("Original Histogram")

        # Enhanced
        axs[1,0].imshow(enhanced, cmap="gray")
        axs[1,0].set_title("Enhanced Image")
        axs[1,0].axis("off")
        axs[1,1].hist(enhanced.ravel(), bins=256, range=(0,255))
        axs[1,1].set_title("Enhanced Histogram")

        plt.tight_layout(rect=[0,0,1,0.96])
        pdf.savefig(fig)   # Save into PDF
        plt.show()         # Show on screen
        plt.close(fig)

    print(f"[INFO] Enhanced image saved: {out_img}")
    print(f"[INFO] PDF report saved: {pdf_path}")

# ---------------- Main ----------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chest X-ray Enhancement CLI Tool")
    parser.add_argument("--input", "-i", required=True, help="Path to input image")
    parser.add_argument("--method", "-m", choices=["hist_eq", "gamma", "gamma_contrast"],
                        default="hist_eq", help="Enhancement method")
    parser.add_argument("--gamma", "-g", type=float, default=0.6, help="Gamma value for gamma correction")
    parser.add_argument("--outdir", "-o", default="results", help="Output directory")
    args = parser.parse_args()

    process_image(args.input, method=args.method, gamma=args.gamma, outdir=args.outdir)
