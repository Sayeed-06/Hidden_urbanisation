import matplotlib.pyplot as plt
import networkx as nx
import os

artifact_dir = r"C:\Users\SAYEED\.gemini\antigravity\brain\112c4333-6a18-4916-9229-0872897ba4ea"

try:
    import networkx as nx
except ImportError:
    import subprocess
    import sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "networkx"])
    import networkx as nx

# Create figure with tall aspect ratio (width=10, height=14) and white background
fig, ax = plt.subplots(figsize=(10, 14))
fig.patch.set_facecolor('white')
ax.set_facecolor('white')

G = nx.DiGraph()

# Nodes
G.add_node("Final Score\n(0-100)", level=0, color='#1f77b4') # Blue

G.add_node("Scale\n[w: +0.54]", level=1, color='#2ca02c') # Green
G.add_node("Infrastructure\n[w: +0.53]", level=1, color='#2ca02c')
G.add_node("Agrarian\n[w: -0.39]", level=1, color='#d62728') # Red
G.add_node("Non-Agrarian\n[w: +0.52]", level=1, color='#2ca02c')

G.add_node("Population (Log)\n(1.00)", level=2, color='#aec7e8')

G.add_node("Hospitals\n(0.35)", level=2, color='#98df8a')
G.add_node("Schools\n(0.50)", level=2, color='#98df8a')
G.add_node("Paved Roads\n(0.57)", level=2, color='#98df8a')
G.add_node("Electricity\n(0.55)", level=2, color='#98df8a')

G.add_node("Cultivators\n(0.26)", level=2, color='#ff9896')
G.add_node("Total Workers\n(0.78)", level=2, color='#ff9896')
G.add_node("Marginal Workers\n(0.57)", level=2, color='#ff9896')

G.add_node("Banks\n(0.32)", level=2, color='#98df8a')
G.add_node("Other Workers\n(0.58)", level=2, color='#98df8a')
G.add_node("Nightlights\n(0.47)", level=2, color='#98df8a')
G.add_node("Literacy Rate\n(0.58)", level=2, color='#98df8a')

# Edges
G.add_edge("Final Score\n(0-100)", "Scale\n[w: +0.54]")
G.add_edge("Final Score\n(0-100)", "Infrastructure\n[w: +0.53]")
G.add_edge("Final Score\n(0-100)", "Agrarian\n[w: -0.39]")
G.add_edge("Final Score\n(0-100)", "Non-Agrarian\n[w: +0.52]")

G.add_edge("Scale\n[w: +0.54]", "Population (Log)\n(1.00)")

G.add_edge("Infrastructure\n[w: +0.53]", "Hospitals\n(0.35)")
G.add_edge("Infrastructure\n[w: +0.53]", "Schools\n(0.50)")
G.add_edge("Infrastructure\n[w: +0.53]", "Paved Roads\n(0.57)")
G.add_edge("Infrastructure\n[w: +0.53]", "Electricity\n(0.55)")

G.add_edge("Agrarian\n[w: -0.39]", "Cultivators\n(0.26)")
G.add_edge("Agrarian\n[w: -0.39]", "Total Workers\n(0.78)")
G.add_edge("Agrarian\n[w: -0.39]", "Marginal Workers\n(0.57)")

G.add_edge("Non-Agrarian\n[w: +0.52]", "Banks\n(0.32)")
G.add_edge("Non-Agrarian\n[w: +0.52]", "Other Workers\n(0.58)")
G.add_edge("Non-Agrarian\n[w: +0.52]", "Nightlights\n(0.47)")
G.add_edge("Non-Agrarian\n[w: +0.52]", "Literacy Rate\n(0.58)")

# Define static positions (Left-to-Right layout)
pos = {
    "Final Score\n(0-100)": (0, 6),
    
    "Scale\n[w: +0.54]": (1, 11),
    "Infrastructure\n[w: +0.53]": (1, 8),
    "Agrarian\n[w: -0.39]": (1, 4),
    "Non-Agrarian\n[w: +0.52]": (1, 0.5),
    
    "Population (Log)\n(1.00)": (2, 11),
    
    "Hospitals\n(0.35)": (2, 9.5),
    "Schools\n(0.50)": (2, 8.5),
    "Paved Roads\n(0.57)": (2, 7.5),
    "Electricity\n(0.55)": (2, 6.5),
    
    "Cultivators\n(0.26)": (2, 5),
    "Total Workers\n(0.78)": (2, 4),
    "Marginal Workers\n(0.57)": (2, 3),
    
    "Banks\n(0.32)": (2, 2),
    "Other Workers\n(0.58)": (2, 1),
    "Nightlights\n(0.47)": (2, 0),
    "Literacy Rate\n(0.58)": (2, -1),
}

colors = [node[1]['color'] for node in G.nodes(data=True)]

# Draw edges first
nx.draw_networkx_edges(G, pos, arrowstyle='->', arrowsize=20, edge_color='gray', width=2, alpha=0.7)

# Draw nodes (boxes)
bbox_props = dict(boxstyle="round,pad=0.5", fc="white", ec="black", lw=2)
for node, (x, y) in pos.items():
    color = G.nodes[node]['color']
    ax.text(x, y, node, ha='center', va='center', fontsize=12, fontweight='bold', 
            bbox=dict(boxstyle="round,pad=0.7", fc=color, ec="black", lw=1.5, alpha=0.9))

plt.title("Algorithmic Tree Architecture & ML PCA Weights", fontsize=18, fontweight='bold', pad=20)
ax.axis('off')

# Set axes limits to fit all nodes nicely
ax.set_xlim(-0.5, 2.5)
ax.set_ylim(-1.5, 12)

out_path = os.path.join(artifact_dir, 'algorithmic_tree_tall.png')
plt.savefig(out_path, format='png', bbox_inches='tight', dpi=300, facecolor='white')
print(f"Saved tall tree architecture to {out_path}")
