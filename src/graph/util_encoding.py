from flatland.utils.rendertools import RenderTool
from flatland.envs.graph.graph_rendering import add_flatland_styling

import matplotlib.pyplot as plt
import networkx as nx

def render(env, renderer=None, figsize=(10, 10)):
    if renderer is None:
        renderer = RenderTool(env, gl="PILSVG")
    renderer.render_env(show=False, show_observations=False, show_predictions=False)
    img = renderer.get_image()
    plt.figure(figsize=figsize)
    plt.imshow(img)
    plt.axis("off")
    plt.show()
    return img

def render_graph(graph: nx.Graph, pos, figsize=(20, 20), node_size=12, arrowsize=8, width=0.8, add_styling=False, env=None):
    _, ax = plt.subplots(figsize=figsize)
    nx.draw_networkx(
        graph,
        pos=pos,
        ax=ax,
        node_size=node_size,
        with_labels=False,
        arrows=True,
        arrowsize=arrowsize,
        width=width,
        node_color="red"
    )
    if add_styling: add_flatland_styling(env, ax)