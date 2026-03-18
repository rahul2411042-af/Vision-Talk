import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os

# Create plots directory if it doesn't exist
os.makedirs("plots", exist_ok=True)

# Dataset based on standard COCO benchmarks for common detection models
# Accuracy (mAP@.5:.95) and Performance (Inference time/Speed)
data = {
    "Model": [
        "YOLOv8n (Our Project)", 
        "YOLOv5n", 
        "YOLOv7-tiny", 
        "Faster R-CNN (ResNet50)", 
        "SSD-MobileNetV2"
    ],
    "mAP": [37.3, 28.0, 33.3, 37.0, 20.2],  # Accuracy on COCO
    "FPS": [150, 220, 110, 25, 60],       # Approx FPS on modern GPU/CPU
    "Parameter Count (M)": [3.2, 1.9, 6.2, 41.5, 3.5]
}

df = pd.DataFrame(data)

# Set modern style
sns.set_theme(style="darkgrid")
plt.rcParams['font.family'] = 'sans-serif'

# --- Accuracy vs Speed Scatter Plot ---
plt.figure(figsize=(12, 7))
scatter = sns.scatterplot(
    data=df, 
    x="FPS", 
    y="mAP", 
    hue="Model", 
    size="Parameter Count (M)", 
    sizes=(100, 1000),
    palette="viridis",
    legend="brief"
)

plt.title("Object Detection Model Comparison: Accuracy vs Speed", fontsize=16, fontweight='bold', pad=20)
plt.xlabel("Inference Speed (FPS)", fontsize=12)
plt.ylabel("Accuracy (mAP @ 0.5:0.95)", fontsize=12)

# Annotate points
for i in range(df.shape[0]):
    plt.text(
        df.FPS[i]+2, 
        df.mAP[i]+0.5, 
        df.Model[i], 
        fontsize=10, 
        fontweight='bold' if "YOLOv8n" in df.Model[i] else 'normal'
    )

# Highlight our model
plt.grid(True, linestyle='--', alpha=0.6)
plt.savefig("plots/accuracy_vs_speed.png", dpi=300, bbox_inches='tight')
plt.close()

# --- Accuracy Bar Chart ---
plt.figure(figsize=(10, 6))
bar_colors = ['#4e79a7' if 'YOLOv8n' in m else '#bab0ac' for m in df['Model']]
sns.barplot(data=df.sort_values("mAP", ascending=False), x="mAP", y="Model", palette="coolwarm")

plt.title("Model Accuracy Comparison (mAP)", fontsize=16, fontweight='bold', pad=20)
plt.xlabel("mAP @ 0.5:0.95 (Higher is Better)", fontsize=12)
plt.ylabel("", fontsize=12)

plt.savefig("plots/accuracy_comparison_bar.png", dpi=300, bbox_inches='tight')
plt.close()

print("Graphs generated successfully in 'plots/' directory:")
print("- plots/accuracy_vs_speed.png")
print("- plots/accuracy_comparison_bar.png")
