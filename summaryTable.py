import pandas as pd
import matplotlib.pyplot as plt

# ===============================
# LOAD RESULTS
# ===============================
df = pd.read_csv("results.csv")

# ===============================
# COMPUTE STATS
# ===============================
mean_vals = df.mean()
std_vals = df.std()

# Extract values
metrics = ["Accuracy", "Precision", "Recall", "F1", "FPR"]

table_data = []

for m in metrics:
    mean = round(mean_vals[m], 4)
    std = round(std_vals[m], 4)
    table_data.append([m, mean, std])

# ===============================
# CREATE TABLE IMAGE
# ===============================
fig, ax = plt.subplots()

ax.axis('off')

table = ax.table(
    cellText=table_data,
    colLabels=["Metric", "Mean", "Std. Deviation"],
    loc='center'
)

# ===============================
# STYLE (IEEE-like clean look)
# ===============================
table.auto_set_font_size(False)
table.set_fontsize(12)
table.scale(1.2, 1.5)

# Bold FPR row
for i, row in enumerate(table_data):
    if row[0] == "FPR":
        for j in range(3):
            table[(i+1, j)].set_text_props(weight='bold')

# ===============================
# SAVE IMAGE
# ===============================
output_path = "table_performance.png"
plt.savefig(output_path, bbox_inches='tight', dpi=300)

print("Table saved as:", output_path)