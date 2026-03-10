import tkinter as tk
from tkinter import ttk, messagebox
import random
import time
import math

# ─────────────────────────────────────────────
#  DATA STRUCTURE
# ─────────────────────────────────────────────

class GameNode:
    """
    Represents one state of the game tree.
    Each node stores the full game state at that moment.
    """
    def __init__(self, number_string, human_score, computer_score,
                 depth, is_maximizing, move=None):
        self.number_string   = list(number_string)   # remaining numbers
        self.human_score     = human_score            # human's current score
        self.computer_score  = computer_score         # computer's current score
        self.depth           = depth                  # depth in tree (0 = root)
        self.is_maximizing   = is_maximizing          # True  → computer's turn
        self.move            = move                   # 'left' or 'right' (how we got here)
        self.children        = []                     # list of child GameNodes
        self.heuristic_value = None                   # assigned by evaluate()

    def is_terminal(self):
        """No numbers left → game over."""
        return len(self.number_string) == 0


# ─────────────────────────────────────────────
#  HEURISTIC EVALUATION FUNCTION
# ─────────────────────────────────────────────

def evaluate(node):
    """
    Heuristic value from the COMPUTER's perspective (higher = better for computer).

    Components:
      1. score_diff      – computer score minus human score (main objective).
      2. edge_advantage  – sum of edge numbers remaining; if it's human's turn
                           those edges are available to the human, which is bad
                           for the computer, so we subtract a fraction of them.
      3. depth_bonus     – prefer winning sooner (less depth = better).
    """
    score_diff = node.computer_score - node.human_score

    edge_advantage = 0
    if node.number_string:
        left_val  = node.number_string[0]
        right_val = node.number_string[-1]
        # If it is the human's turn next they can pick those edges → bad for computer
        if node.is_maximizing:        # computer is about to move → edges are ours to grab
            edge_advantage = 0.3 * (left_val + right_val)
        else:                          # human is about to move → edges available to human
            edge_advantage = -0.3 * (left_val + right_val)

    depth_bonus = -0.01 * node.depth   # slight preference for quicker wins

    return score_diff + edge_advantage + depth_bonus


# ─────────────────────────────────────────────
#  GAME TREE GENERATION
# ─────────────────────────────────────────────

nodes_generated = 0   # global counters reset each computer move
nodes_evaluated = 0

def generate_tree(node, max_depth):
    """
    Recursively build the game tree from `node` down to `max_depth`.
    Each node can produce at most 2 children (pick left or pick right).
    """
    global nodes_generated, nodes_evaluated

    if node.is_terminal() or node.depth >= max_depth:
        node.heuristic_value = evaluate(node)
        nodes_evaluated += 1
        return

    for side in ['left', 'right']:
        if not node.number_string:
            break

        new_string = list(node.number_string)

        if side == 'left':
            picked = new_string.pop(0)
        else:
            picked = new_string.pop(-1)

        if node.is_maximizing:          # computer just moved → subtract from computer
            new_computer = node.computer_score - picked
            new_human    = node.human_score
        else:                           # human just moved → subtract from human
            new_computer = node.computer_score
            new_human    = node.human_score - picked

        child = GameNode(
            number_string   = new_string,
            human_score     = new_human,
            computer_score  = new_computer,
            depth           = node.depth + 1,
            is_maximizing   = not node.is_maximizing,
            move            = side
        )
        nodes_generated += 1
        node.children.append(child)
        generate_tree(child, max_depth)


# ─────────────────────────────────────────────
#  MINIMAX ALGORITHM
# ─────────────────────────────────────────────

def minimax(node, depth, is_maximizing):
    """
    Standard Minimax – N-ply look-ahead.
    Returns the best heuristic value reachable from this node.
    """
    if depth == 0 or node.is_terminal():
        return evaluate(node)

    if is_maximizing:
        best = -math.inf
        for child in node.children:
            val  = minimax(child, depth - 1, False)
            best = max(best, val)
        return best
    else:
        best = math.inf
        for child in node.children:
            val  = minimax(child, depth - 1, True)
            best = min(best, val)
        return best


# ─────────────────────────────────────────────
#  ALPHA-BETA ALGORITHM
# ─────────────────────────────────────────────

def alpha_beta(node, depth, alpha, beta, is_maximizing):
    """
    Alpha-Beta pruning – N-ply look-ahead.
    Prunes branches that cannot influence the final decision.
    """
    if depth == 0 or node.is_terminal():
        return evaluate(node)

    if is_maximizing:
        value = -math.inf
        for child in node.children:
            value = max(value, alpha_beta(child, depth - 1, alpha, beta, False))
            alpha = max(alpha, value)
            if alpha >= beta:
                break           # β-cutoff (prune remaining children)
        return value
    else:
        value = math.inf
        for child in node.children:
            value = min(value, alpha_beta(child, depth - 1, alpha, beta, True))
            beta = min(beta, value)
            if alpha >= beta:
                break           # α-cutoff (prune remaining children)
        return value


# ─────────────────────────────────────────────
#  COMPUTER MOVE SELECTOR
# ─────────────────────────────────────────────

TREE_DEPTH = 6   # how many plies to look ahead

def get_computer_move(number_string, human_score, computer_score, algorithm):
    """
    Build a game tree rooted at the current state and pick the best move
    using the chosen algorithm. Returns ('left' or 'right', stats_dict).
    """
    global nodes_generated, nodes_evaluated
    nodes_generated = 0
    nodes_evaluated = 0

    root = GameNode(
        number_string   = number_string,
        human_score     = human_score,
        computer_score  = computer_score,
        depth           = 0,
        is_maximizing   = True    # computer is maximizer
    )
    nodes_generated += 1
    generate_tree(root, TREE_DEPTH)

    start_time = time.time()

    best_val  = -math.inf
    best_move = None

    for child in root.children:
        if algorithm == "Minimax":
            val = minimax(child, TREE_DEPTH - 1, False)
        else:
            val = alpha_beta(child, TREE_DEPTH - 1, -math.inf, math.inf, False)

        if val > best_val:
            best_val  = val
            best_move = child.move

    elapsed = time.time() - start_time

    stats = {
        "nodes_generated": nodes_generated,
        "nodes_evaluated": nodes_evaluated,
        "move_time"       : round(elapsed, 4)
    }
    return best_move, stats


# ─────────────────────────────────────────────
#  GUI – MAIN APPLICATION
# ─────────────────────────────────────────────

class NumberGameApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Number String Game")
        self.root.resizable(False, False)
        self.root.configure(bg="#1a1a2e")

        # ── game state variables ──
        self.number_string   = []
        self.human_score     = 80
        self.computer_score  = 80
        self.human_turn      = True
        self.game_active     = False

        # ── experiment log ──
        self.experiment_log  = []      # list of dicts per game
        self.current_game_nodes_gen  = 0
        self.current_game_nodes_eval = 0
        self.current_game_times      = []

        self._build_ui()

    # ── UI construction ──────────────────────

    def _build_ui(self):
        DARK_BG   = "#1a1a2e"
        CARD_BG   = "#16213e"
        ACCENT    = "#0f3460"
        HIGHLIGHT = "#e94560"
        TEXT      = "#eaeaea"
        SUBTEXT   = "#a0a0b0"

        # ── top bar ──
        top = tk.Frame(self.root, bg=DARK_BG, pady=12)
        top.pack(fill="x")
        tk.Label(top, text="NUMBER STRING GAME", font=("Courier New", 20, "bold"),
                 bg=DARK_BG, fg=HIGHLIGHT).pack()
        tk.Label(top, text="Minimax  vs  Alpha-Beta  |  Two-Player Strategy",
                 font=("Courier New", 9), bg=DARK_BG, fg=SUBTEXT).pack()

        # ── settings row ──
        settings = tk.Frame(self.root, bg=CARD_BG, padx=16, pady=12)
        settings.pack(fill="x", padx=20, pady=(0, 10))

        # string length
        tk.Label(settings, text="String Length:", font=("Courier New", 10),
                 bg=CARD_BG, fg=TEXT).grid(row=0, column=0, padx=(0,6), sticky="w")
        self.length_var = tk.IntVar(value=15)
        length_spin = tk.Spinbox(settings, from_=15, to=25, textvariable=self.length_var,
                                  width=4, font=("Courier New", 10),
                                  bg=ACCENT, fg=TEXT, buttonbackground=ACCENT,
                                  relief="flat", highlightthickness=0)
        length_spin.grid(row=0, column=1, padx=(0, 20), sticky="w")

        # who starts
        tk.Label(settings, text="First Move:", font=("Courier New", 10),
                 bg=CARD_BG, fg=TEXT).grid(row=0, column=2, padx=(0,6), sticky="w")
        self.first_var = tk.StringVar(value="Human")
        ttk.Combobox(settings, textvariable=self.first_var,
                     values=["Human", "Computer"], state="readonly",
                     width=10, font=("Courier New", 10)).grid(row=0, column=3, padx=(0,20))

        # algorithm
        tk.Label(settings, text="Algorithm:", font=("Courier New", 10),
                 bg=CARD_BG, fg=TEXT).grid(row=0, column=4, padx=(0,6), sticky="w")
        self.algo_var = tk.StringVar(value="Alpha-Beta")
        ttk.Combobox(settings, textvariable=self.algo_var,
                     values=["Minimax", "Alpha-Beta"], state="readonly",
                     width=12, font=("Courier New", 10)).grid(row=0, column=5, padx=(0,20))

        # new game button
        tk.Button(settings, text="▶  NEW GAME", font=("Courier New", 10, "bold"),
                  bg=HIGHLIGHT, fg="white", relief="flat", padx=12, pady=4,
                  cursor="hand2", command=self.new_game).grid(row=0, column=6)

        # ── score board ──
        scores = tk.Frame(self.root, bg=DARK_BG)
        scores.pack(fill="x", padx=20, pady=(0, 10))

        self.human_frame = tk.Frame(scores, bg=CARD_BG, padx=20, pady=10)
        self.human_frame.pack(side="left", expand=True, fill="both", padx=(0,8))
        tk.Label(self.human_frame, text="YOU", font=("Courier New", 11, "bold"),
                 bg=CARD_BG, fg=SUBTEXT).pack()
        self.human_score_lbl = tk.Label(self.human_frame, text="80",
                                         font=("Courier New", 36, "bold"),
                                         bg=CARD_BG, fg="#4cc9f0")
        self.human_score_lbl.pack()
        self.human_tag = tk.Label(self.human_frame, text="",
                                   font=("Courier New", 9), bg=CARD_BG, fg=HIGHLIGHT)
        self.human_tag.pack()

        self.comp_frame = tk.Frame(scores, bg=CARD_BG, padx=20, pady=10)
        self.comp_frame.pack(side="right", expand=True, fill="both", padx=(8,0))
        tk.Label(self.comp_frame, text="COMPUTER", font=("Courier New", 11, "bold"),
                 bg=CARD_BG, fg=SUBTEXT).pack()
        self.comp_score_lbl = tk.Label(self.comp_frame, text="80",
                                        font=("Courier New", 36, "bold"),
                                        bg=CARD_BG, fg="#f72585")
        self.comp_score_lbl.pack()
        self.comp_tag = tk.Label(self.comp_frame, text="",
                                  font=("Courier New", 9), bg=CARD_BG, fg=HIGHLIGHT)
        self.comp_tag.pack()

        # ── number string display ──
        string_outer = tk.Frame(self.root, bg=DARK_BG)
        string_outer.pack(fill="x", padx=20, pady=(0, 10))

        tk.Label(string_outer, text="NUMBER STRING", font=("Courier New", 9),
                 bg=DARK_BG, fg=SUBTEXT).pack(anchor="w")

        self.string_frame = tk.Frame(string_outer, bg=CARD_BG, pady=10)
        self.string_frame.pack(fill="x")

        # ── pick buttons ──
        btn_row = tk.Frame(self.root, bg=DARK_BG)
        btn_row.pack(pady=(0, 8))

        self.left_btn = tk.Button(btn_row, text="◀  PICK LEFT",
                                   font=("Courier New", 11, "bold"),
                                   bg=ACCENT, fg=TEXT, relief="flat",
                                   padx=18, pady=8, cursor="hand2",
                                   state="disabled", command=lambda: self.human_move("left"))
        self.left_btn.pack(side="left", padx=8)

        self.right_btn = tk.Button(btn_row, text="PICK RIGHT  ▶",
                                    font=("Courier New", 11, "bold"),
                                    bg=ACCENT, fg=TEXT, relief="flat",
                                    padx=18, pady=8, cursor="hand2",
                                    state="disabled", command=lambda: self.human_move("right"))
        self.right_btn.pack(side="left", padx=8)

        # ── status label ──
        self.status_lbl = tk.Label(self.root,
                                    text="Press NEW GAME to start",
                                    font=("Courier New", 11),
                                    bg=DARK_BG, fg=SUBTEXT, pady=4)
        self.status_lbl.pack()

        # ── stats bar ──
        stats_frame = tk.Frame(self.root, bg=CARD_BG, padx=16, pady=8)
        stats_frame.pack(fill="x", padx=20, pady=(4, 8))
        tk.Label(stats_frame, text="Last Move Stats →",
                 font=("Courier New", 9), bg=CARD_BG, fg=SUBTEXT).pack(side="left", padx=(0,12))
        self.stats_lbl = tk.Label(stats_frame,
                                   text="Nodes generated: —   Nodes evaluated: —   Time: —",
                                   font=("Courier New", 9), bg=CARD_BG, fg=TEXT)
        self.stats_lbl.pack(side="left")

        # ── experiment log ──
        log_frame = tk.Frame(self.root, bg=DARK_BG, padx=20)
        log_frame.pack(fill="both", expand=True, pady=(0, 12))
        tk.Label(log_frame, text="EXPERIMENT LOG",
                 font=("Courier New", 9, "bold"), bg=DARK_BG, fg=SUBTEXT).pack(anchor="w")

        cols = ("Game", "Algorithm", "Winner", "Nodes Gen.", "Nodes Eval.", "Avg Time/Move")
        self.tree = ttk.Treeview(log_frame, columns=cols, show="headings", height=6)
        for c in cols:
            self.tree.heading(c, text=c)
            self.tree.column(c, width=110, anchor="center")
        self.tree.pack(fill="x")

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Treeview",
                         background="#16213e", foreground="#eaeaea",
                         fieldbackground="#16213e", font=("Courier New", 9))
        style.configure("Treeview.Heading",
                         background="#0f3460", foreground="#eaeaea",
                         font=("Courier New", 9, "bold"))

    # ── game logic ────────────────────────────

    def new_game(self):
        length = self.length_var.get()
        self.number_string   = [random.randint(1, 3) for _ in range(length)]
        self.human_score     = 80
        self.computer_score  = 80
        self.game_active     = True
        self.human_turn      = (self.first_var.get() == "Human")

        self.current_game_nodes_gen  = 0
        self.current_game_nodes_eval = 0
        self.current_game_times      = []

        self._refresh_display()

        if not self.human_turn:
            self.root.after(400, self.computer_move)

    def _refresh_display(self):
        self.human_score_lbl.config(text=str(self.human_score))
        self.comp_score_lbl.config(text=str(self.computer_score))

        # highlight whose turn it is
        CARD_BG   = "#16213e"
        ACTIVE_BG = "#0f3460"
        if self.game_active:
            if self.human_turn:
                self.human_frame.config(bg=ACTIVE_BG)
                self.human_score_lbl.config(bg=ACTIVE_BG)
                self.human_tag.config(bg=ACTIVE_BG, text="← YOUR TURN")
                self.comp_frame.config(bg=CARD_BG)
                self.comp_score_lbl.config(bg=CARD_BG)
                self.comp_tag.config(bg=CARD_BG, text="")
            else:
                self.comp_frame.config(bg=ACTIVE_BG)
                self.comp_score_lbl.config(bg=ACTIVE_BG)
                self.comp_tag.config(bg=ACTIVE_BG, text="← THINKING...")
                self.human_frame.config(bg=CARD_BG)
                self.human_score_lbl.config(bg=CARD_BG)
                self.human_tag.config(bg=CARD_BG, text="")

        # draw number string
        for w in self.string_frame.winfo_children():
            w.destroy()

        COLORS = {1: "#4cc9f0", 2: "#7b2d8b", 3: "#f72585"}
        for i, num in enumerate(self.number_string):
            col = COLORS.get(num, "#ffffff")
            lbl = tk.Label(self.string_frame, text=str(num),
                           font=("Courier New", 14, "bold"),
                           bg=col, fg="white", width=3, pady=6,
                           relief="flat")
            # highlight ends
            if i == 0 or i == len(self.number_string) - 1:
                lbl.config(relief="solid", bd=2)
            lbl.pack(side="left", padx=2)

        # buttons
        active = self.game_active and self.human_turn
        state  = "normal" if active else "disabled"
        self.left_btn.config(state=state)
        self.right_btn.config(state=state)

        # status
        if self.game_active:
            who = "Your turn" if self.human_turn else "Computer is thinking..."
            self.status_lbl.config(text=who, fg="#eaeaea")

    def human_move(self, side):
        if not self.game_active or not self.human_turn:
            return
        self._apply_move(side, is_human=True)
        if self.game_active:
            self.human_turn = False
            self._refresh_display()
            self.root.after(600, self.computer_move)

    def computer_move(self):
        if not self.game_active:
            return
        algo = self.algo_var.get()
        side, stats = get_computer_move(
            self.number_string, self.human_score, self.computer_score, algo)

        self.current_game_nodes_gen  += stats["nodes_generated"]
        self.current_game_nodes_eval += stats["nodes_evaluated"]
        self.current_game_times.append(stats["move_time"])

        self.stats_lbl.config(
            text=f"Nodes generated: {stats['nodes_generated']}   "
                 f"Nodes evaluated: {stats['nodes_evaluated']}   "
                 f"Time: {stats['move_time']}s")

        self._apply_move(side, is_human=False)
        if self.game_active:
            self.human_turn = True
            self._refresh_display()

    def _apply_move(self, side, is_human):
        if side == "left":
            picked = self.number_string.pop(0)
        else:
            picked = self.number_string.pop(-1)

        if is_human:
            self.human_score -= picked
            mover = "You"
        else:
            self.computer_score -= picked
            mover = "Computer"

        self._refresh_display()
        self.status_lbl.config(
            text=f"{mover} picked {picked} from the {side} end.")

        if len(self.number_string) == 0:
            self._end_game()

    def _end_game(self):
        self.game_active = False
        self.left_btn.config(state="disabled")
        self.right_btn.config(state="disabled")

        CARD_BG = "#16213e"
        self.human_frame.config(bg=CARD_BG)
        self.human_score_lbl.config(bg=CARD_BG)
        self.human_tag.config(bg=CARD_BG, text="")
        self.comp_frame.config(bg=CARD_BG)
        self.comp_score_lbl.config(bg=CARD_BG)
        self.comp_tag.config(bg=CARD_BG, text="")

        if self.human_score > self.computer_score:
            winner = "Human"
            msg    = f"🏆 You WIN!  ({self.human_score} vs {self.computer_score})"
            col    = "#4cc9f0"
        elif self.computer_score > self.human_score:
            winner = "Computer"
            msg    = f"🤖 Computer WINS!  ({self.computer_score} vs {self.human_score})"
            col    = "#f72585"
        else:
            winner = "Draw"
            msg    = f"🤝 It's a DRAW!  ({self.human_score} = {self.computer_score})"
            col    = "#ffd166"

        self.status_lbl.config(text=msg, fg=col)

        avg_time = round(sum(self.current_game_times) / max(len(self.current_game_times), 1), 4)
        game_num = len(self.experiment_log) + 1

        record = {
            "game"         : game_num,
            "algorithm"    : self.algo_var.get(),
            "winner"       : winner,
            "nodes_gen"    : self.current_game_nodes_gen,
            "nodes_eval"   : self.current_game_nodes_eval,
            "avg_time"     : avg_time
        }
        self.experiment_log.append(record)

        self.tree.insert("", "end", values=(
            game_num,
            record["algorithm"],
            winner,
            record["nodes_gen"],
            record["nodes_eval"],
            f"{avg_time}s"
        ))


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    root = tk.Tk()
    app  = NumberGameApp(root)
    root.mainloop()
