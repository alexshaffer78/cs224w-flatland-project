import networkx as nx
from collections import defaultdict

DIRS = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}
DIRS_R = {(-1, 0): 0, (0, 1): 1, (1, 0): 2, (0, -1): 3}

class TrackGraphs:
    def __init__(self, grid):
        """Track graphs class takes a Flatland env.rail.grid and convertes the underlying track
        graph to one of four different formulations stored as attributes."""
        self.grid = grid
        # attributes with different track types grouped as sets
        self.cells = self._rail_cells()
        self.junctions = self._find_segment_junctions()
        self.dead_ends = self._find_dead_ends()
        self.simples = self._find_simples()
        self.simple_switches = self._find_simple_switches()
        self.y_switches = self._find_y_switches()
        self.diamonds = self._find_diamonds()
        self.single_slips = self._find_single_slips()
        self.double_slips = self._find_double_slips()

        # graph formulations 
        self.lossless_digraph_G, self.cell_nodes = self.lossless_digraph() # formulation 1
        self.condensed_digraph_G, self.seg_map_dir, self.seg_offset = self.condensed_digraph() # formulation 2
        self.undirected_G = self.undirected_graph() # formulation 3
        self.condensed_undirected_G, self.seg_map_undir = self.condensed_undirected() # formulation 4


    ### Functions to extract 4 different graph representations ### 

    def lossless_digraph(self):
        """This TrackGraphs method provides a lossless formulation of the original rail network structure. We maintain nodes
        as (r, c, h) in this formulation. It relies on Flatlands environment grid."""
        G = nx.DiGraph()
        cell_nodes = defaultdict(list) # for each (r, c) tracks valid headings

        # node definition for valid (r, c, h), self.cells attribute gives all (r, c, h) in track
        for r, c in sorted(self.cells): 
            grid_value = int(self.grid[r, c])
            headings = [h for h in range(4) if self.exits(grid_value, h)]
            for h in headings:
                G.add_node((r, c, h),
                    ntype="track",
                    cell=(r, c), 
                    heading=h,
                    ctype=self.cell_type((r, c)),
                    junction=(r, c) in self.junctions,
                    num_exits=0,
                )
                cell_nodes[(r, c)].append((r, c, h))

            # add directed edge between from src to dest node possible to traverse in a single step
            for h in headings:
                for e in self.exits(grid_value, h): # valid exits
                    G.add_edge((r, c, h), (r + DIRS[e][0], c + DIRS[e][1], e), etype="move")
                    G.nodes[(r, c, h)]["num_exits"] += 1
            
            # adds the same_cell edges between nodes occupying same position
            for h1 in headings:
                for h2 in headings:
                    if (h1 != h2):
                        G.add_edge((r, c, h1), (r, c, h2), etype="same_cell")

        return G, dict(cell_nodes) 
    
    def condensed_digraph(self):
        """The formulation adds a level of abstraction to the lossless_digraph by condensing long stretches
        of simple track (i.e. not junction) to allow better information propagation."""
        simple = nx.DiGraph()
        res = nx.DiGraph()

        # copy over the simple track segments i.e. not junctions
        for node, d in self.lossless_digraph_G.nodes(data=True):
            if not d["junction"]: simple.add_node(node, dead_end = (d["ctype"]=="dead_end"))
        for n1, n2, d in self.lossless_digraph_G.edges(data=True):
            if n1 in simple.nodes() and n2 in simple.nodes() and d["etype"]=="move":
                simple.add_edge(n1, n2)

        seg_map = dict() # maps nodes in lossless to this graph
        seg_offset = dict() # maps nodes in lossless to offset length in condensed digraph

        # iterate through simple track segments and condense connected components
        for k, subgraph in enumerate(nx.weakly_connected_components(simple)):
            start = end = next(iter(subgraph))
            ctype = "simple"
            for node in subgraph:
                # no in_degree --> start
                if not simple.in_degree(node):
                    start = node
                # no out_degree --> end
                if not simple.out_degree(node):
                    end = node
                # dead end 
                if simple.nodes[node]["dead_end"]:
                    ctype = "dead_end"
            
            # each connected component is a node 
            res.add_node(k, start=start, end=end, ntype="track", ctype=ctype, length=len(subgraph), junction=False, num_exits=1)

            # map nodes across graph formulations, seg_offset stores how many steps node is from in_degree 0 
            node, i = start, 0
            while True:
                seg_map[node] = k
                seg_offset[node] = i
                nxt = list(simple.successors(node))
                if not nxt or nxt[0]==start:
                    break
                i += 1
                node = nxt[0]
        
        # add junction nodes back in
        for node, d in self.lossless_digraph_G.nodes(data=True):
            if d["junction"]: 
                res.add_node(node, start=node, end=node, **d, length=1)
                seg_map[node] = node
                seg_offset[node] = 0

        # add edges back in
        for n1, n2, d in self.lossless_digraph_G.edges(data=True):
            if seg_map[n1] != seg_map[n2]: # in different connnected components
                res.add_edge(seg_map[n1], seg_map[n2], **d)

        return res, seg_map, seg_offset 
    
    def undirected_graph(self):
        """This TrackGraphs method provides an undirected formulation of the original rail network structure. We maintain nodes
        as (r, c) in this formulation. It relies on Flatlands environment grid."""
        G = nx.Graph()
        for r, c in sorted(self.cells):
            grid_value = int(self.grid[r, c])

            # a 16 bit string in Flatland Env gives exit headings given heading
            mask = 0b1000000000000000
            # not a feature in final PyG formulation
            bit_features = [int(bool((mask >> i) & grid_value)) for i in range(16)] 

            # add in track nodes
            G.add_node((r, c), 
                ntype = "track",
                ctype=self.cell_type((r, c)),
                junction=(r, c) in self.junctions,
                bit_features=bit_features
            )

            # add in move edges 
            for h in range(4):
                for e in self.exits(grid_value, h):
                    G.add_edge((r, c), (r + DIRS[e][0], c + DIRS[e][1]), etype="move")

        return G
    
    def condensed_undirected(self):
        """Condensed long stretches of simple track."""
        simple = nx.Graph()
        res = nx.Graph()

        # get non-junction nodes
        for node, d in self.undirected_G.nodes(data=True):
            if not d["junction"]: simple.add_node(node, dead_end = (d["ctype"]=="dead_end"))
        for n1, n2, d in self.undirected_G.edges(data=True):
            if n1 in simple.nodes() and n2 in simple.nodes():
                simple.add_edge(n1, n2)

        seg_map = dict()

        # condense simply connected graphs of simple nodes into single graph
        for k, subgraph in enumerate(nx.connected_components(simple)):
            end_points = set()
            ctype = "simple"
            for node in subgraph:
                if simple.degree(node) <= 1:
                    end_points.add(node)
                if simple.nodes[node]["dead_end"]:
                    ctype = "dead_end"
            
            if not len(end_points):
                end_points = {next(iter(subgraph))}
            
            # for dead ends it is possible for a train to double back on the track segment 
            length = 2 * len(subgraph) - 1 if ctype=="dead_end" else len(subgraph)
            # gets 16 bit string for entire segment; not used in final PyG encoding
            bit_features = self.get_bit_features_undirected(subgraph, end_points, ctype)

            # single node for connected component 
            res.add_node(k, end_points=end_points, ntype = "track", length=length, ctype=ctype, junction=False, bit_features=bit_features)
            for node in subgraph:
                seg_map[node] = k
        
        # add back in junction nodes
        for node, d in self.undirected_G.nodes(data=True):
            if d["junction"]:
                res.add_node(node, **d, length=1)
                seg_map[node] = node
        # add back in edges 
        for n1, n2, d in self.undirected_G.edges(data=True):
            if seg_map[n1] != seg_map[n2]:
                res.add_edge(seg_map[n1], seg_map[n2], **d)

        return res, seg_map
    
    ### Helpers to extract node features ###
    
    def get_bit_features_undirected(self, subgraph, end_points, ctype):
        """Reconstructs 16 bit Flatland env heading for undirected condensed formulation.
        subgraph: connected component in nx.connected_components(simple)
        end_points: set containing (r, c) of start and end points in graph
        ctype: cell_type
        """
        grid_value = 0x0000
        mask = 0b1000000000000000
        if len(subgraph) == 1: # length one keep bit string as is
            r, c = next(iter(subgraph))
            grid_value = int(self.grid[r][c]) # 
        elif ctype == "dead_end": # dead end need to reconstruct 16 bit string
            for n in end_points:
                if not self.dead_end(int(self.grid[n[0]][n[1]])): # found end point
                    node = n
                    break
            for n in self.undirected_G.neighbors(node): # extract bit heading encoding using neighboring track node
                if self.undirected_G.nodes[n]["junction"]:
                    h = DIRS_R[(n[0] - node[0], n[1] - node[1])]
                    grid_value = 1 << ((3- ((h + 2) % 4)) * 4 + (3 - h))
        elif len(end_points) == 2: # two endpoints i.e. not a deadend
            node1, node2 = end_points
            h1, h2 = None, None
            # find heading of one of endpoints
            for n in self.undirected_G.neighbors(node1):
                if self.undirected_G.nodes[n]["junction"]:
                    h1 = DIRS_R[(n[0] - node1[0], n[1] - node1[1])]
            # find heading of other endpoint
            for n in self.undirected_G.neighbors(node2):
                if self.undirected_G.nodes[n]["junction"]:
                    h2 = DIRS_R[(n[0] - node2[0], n[1] - node2[1])]
            # bitwise manipulation of the two headings to extract new bit heading encoding for the condensed track
            grid_value |= 1 << ((3- ((h2 + 2) % 4)) * 4 + (3 - h1))
            grid_value |= 1 << ((3- ((h1 + 2) % 4)) * 4 + (3 - h2))
        
        # return bit string as 1 hot encoding
        return [int(bool((mask >> i) & grid_value)) for i in range(16)]

    def exits(self, grid_value, heading):
        """grid_value: entry of env.rail.dist (16 bits)
        heading: current heading 0, 1, 2, 3 -- N, E, S, W
        find valid exit directions
        """
        bits = (int(grid_value) >> ((3 - heading) * 4)) & 0xF
        dir_mask = [0b1000, 0b100, 0b10, 0b1]
        return [exit for exit in range(len(dir_mask)) if dir_mask[exit] & bits]

    def junction(self, grid_value):
        """
        grid_value: entry of env.rail.dist (16 bits)
        find whether track segment is a junction
        """
        dir = (int(grid_value) & 0xFFFF).bit_count()
        return dir > 2

    def simple_switch(self, grid_value):
        """
        grid_value: entry of env.rail.dist (16 bits)
        find whether track is a simple switch (junction type)
        """
        dir = (int(grid_value) & 0xFFFF).bit_count()
        if dir == 4:
            if (0b1 & (int(grid_value) >> 15) & (int(grid_value) >> 5)) ^ (0b1 & (int(grid_value) >> 10) & (int(grid_value) >> 0)):
                return True  
        return False 

    def diamond(self, grid_value):
        """
        grid_value: entry of env.rail.dist (16 bits)
        find whether track is a diamond (junction type)
        """
        dir = (int(grid_value) & 0xFFFF).bit_count()
        if dir == 4:
            if (0b1 & (int(grid_value) >> 15) & (int(grid_value) >> 5)) & (0b1 & (int(grid_value) >> 10) & (int(grid_value) >> 0)):
                return True 
        return False 

    def y_switch(self, grid_value):
        """
        grid_value: entry of env.rail.dist (16 bits)
        find whether track is a y_switch (junction type)
        """
        dir = (int(grid_value) & 0xFFFF).bit_count()
        if dir == 4:
            if not ((0b1 & (int(grid_value) >> 15) & (int(grid_value) >> 5)) | (0b1 & (int(grid_value) >> 10) & (int(grid_value) >> 0))):
                return True 
        return False 

    def single_slip(self, grid_value):
        """
        grid_value: entry of env.rail.dist (16 bits)
        find whether track is a single_slip (junction type)
        """
        dir = (int(grid_value) & 0xFFFF).bit_count()
        if dir == 6:
            return True
        return False

    def double_slip(self, grid_value):
        """
        grid_value: entry of env.rail.dist (16 bits)
        find whether track is a double_slip (junction type)
        """
        dir = (int(grid_value) & 0xFFFF).bit_count()
        if dir == 8:
            return True 
        return False

    def dead_end(self, grid_value):
        """
        grid_value: entry of env.rail.dist (16 bits)
        find whether track is a dead_end
        """
        if (0b1 & (int(grid_value) >> 13)) | (0b1 & (int(grid_value) >> 7)) | (0b1 & (int(grid_value) >> 8)) | (0b1 & (int(grid_value) >> 2)):
            return True
        return False
    
    def _rail_cells(self):
        """find (r, c) where there is a segment of track"""
        cells = set()
        for r in range(len(self.grid)):
            for c in range(len(self.grid[0])):
                if self.grid[r, c]: cells.add((r, c))
        return cells
    
    def _find_segment_junctions(self):
        """Any junction type"""
        junctions = set()
        for cell in self.cells:
            if self.junction(int(self.grid[cell[0], cell[1]])):
                junctions.add(cell)
        return junctions

    def _find_dead_ends(self):
        """Dead ends"""
        dead_ends = set()
        for cell in self.cells:
            if self.dead_end(int(self.grid[cell[0], cell[1]])):
                dead_ends.add(cell)
        return dead_ends 

    def _find_simples(self):
        """One entrance, one exit"""
        straight_curve = set()
        for cell in self.cells:
            dir = (int(self.grid[cell[0], cell[1]]) & 0xFFFF).bit_count()
            if dir == 2 and not self.dead_end(int(self.grid[cell[0], cell[1]])):
                straight_curve.add(cell)

        return straight_curve 

    def _find_simple_switches(self):
        """Find simple switch node types"""
        simple_switches = set()
        for cell in self.cells:
            if self.simple_switch(int(self.grid[cell[0], cell[1]])):
                simple_switches.add(cell)

        return simple_switches

    def _find_y_switches(self):
        """Find y_switch junction types"""
        y_switches = set()
        for cell in self.cells:
            if self.y_switch(int(self.grid[cell[0], cell[1]])):
                y_switches.add(cell)

        return y_switches

    def _find_diamonds(self):
        """Find diamond junction types"""
        diamonds = set()
        for cell in self.cells:
            if self.diamond(int(self.grid[cell[0], cell[1]])):
                diamonds.add(cell)

        return diamonds

    def _find_single_slips(self):
        """Find single slip junction types"""
        single_slips = set()
        for cell in self.cells:
            if self.single_slip(int(self.grid[cell[0], cell[1]])):
                single_slips.add(cell)

        return single_slips

    def _find_double_slips(self):
        """Find double slip junction types"""
        double_slips = set()
        for cell in self.cells:
            if self.double_slip(int(self.grid[cell[0], cell[1]])):
                double_slips.add(cell)

        return double_slips

    def cell_type(self, cell):
        """returns consistent labeling of a track cell type across all formulations"""
        grid_value = int(self.grid[cell[0], cell[1]])
        if self.dead_end(grid_value): return "dead_end"
        if self.simple_switch(grid_value): return "simple_switch"
        if self.y_switch(grid_value): return "y_switch"
        if self.diamond(grid_value): return "diamond"
        if self.single_slip(grid_value): return "single_slip"
        if self.double_slip(grid_value): return "double_slip"
        return "simple" 
