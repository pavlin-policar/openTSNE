from openTSNE.quad_tree cimport QuadTree
import numpy as np


def print_tree(QuadTree tree):
    """Print the quad tree in a readable textual format."""
    cdef Py_ssize_t node
    ends = []  # Where the subtrees of the current node's ancestors end
    for node in range(tree.num_nodes):
        while ends and ends[-1] <= node:
            ends.pop()
        print('\t' * len(ends) + '%s%s (%d) %s' % (
            'Root' if node == 0 else 'Node',
            ' [+]' if tree.nodes[node].next > node + 1 else '',
            tree.nodes[node].num_points,
            _str_point(_center_of_mass(tree, node)),
        ))
        ends.append(tree.nodes[node].next)


def _str_point(point):
    return '(%s)' % ', '.join('%.4f' % x for x in point)


cdef _center_of_mass(QuadTree tree, Py_ssize_t node):
    cdef Py_ssize_t d
    return [tree.centers_of_mass[node * tree.n_dims + d] for d in range(tree.n_dims)]


def plot_tree(QuadTree tree, data):
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    assert isinstance(data, np.ndarray), '`data` must be np.ndarray'

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111)
    ax.set_xticks([]), ax.set_yticks([]), ax.axis('off')

    # The tree does not store the boxes, so derive them on the way down
    cdef Py_ssize_t node
    ancestors = [(tree.num_nodes, (data.min(axis=0) + data.max(axis=0)) / 2)]
    for node in range(tree.num_nodes):
        length = np.sqrt(tree.nodes[node].sq_length)
        while ancestors[-1][0] <= node:
            ancestors.pop()
        center = ancestors[-1][1]
        if node > 0:
            above = np.array(_center_of_mass(tree, node)) > center
            center = center + np.where(above, length, -length) / 2
        ancestors.append((tree.nodes[node].next, center))
        ax.add_patch(patches.Rectangle(
            center - length / 2, length, length, fill=False
        ))

    plt.scatter(data[:, 0], data[:, 1], s=20)

    plt.savefig("quadtree.png", dpi=80, transparent=True, bbox_inches="tight")
    plt.show()
