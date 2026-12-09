import Lean

namespace LinkageAudit

def loss (prediction truth : Bool) : Int :=
  if prediction = truth then 0 else 1

def bit (value : Bool) : Int := if value then 1 else 0

theorem binary_difference (a b y : Bool) :
    loss a y - loss b y = (bit a - bit b) * (1 - 2 * bit y) := by
  cases a <;> cases b <;> cases y <;> decide

structure Edge where
  cost : Int
  rowPotential : Int
  colPotential : Int

def costs (edges : List Edge) : Int := (edges.map Edge.cost).sum
def rowSum (edges : List Edge) : Int := (edges.map Edge.rowPotential).sum
def colSum (edges : List Edge) : Int := (edges.map Edge.colPotential).sum

theorem dual_valid (edges : List Edge)
    (valid : ∀ e ∈ edges, e.rowPotential + e.colPotential ≤ e.cost) :
    rowSum edges + colSum edges ≤ costs edges := by
  induction edges with
  | nil => decide
  | cons e rest ih =>
    have head := valid e (by simp)
    have tail := ih (by
      intro other mem
      exact valid other (List.mem_cons_of_mem e mem))
    change e.rowPotential + rowSum rest + (e.colPotential + colSum rest) ≤ e.cost + costs rest
    omega

theorem perm_sum {xs ys : List Int} (h : xs.Perm ys) : xs.sum = ys.sum := by
  induction h with
  | nil => rfl
  | cons _ _ ih => simp [ih]
  | swap _ _ _ =>
    simp only [List.sum_cons]
    omega
  | trans _ _ a b => exact a.trans b

theorem optimum_of_tight_dual (chosen other : List Edge)
    (rowPerm : (chosen.map Edge.rowPotential).Perm (other.map Edge.rowPotential))
    (colPerm : (chosen.map Edge.colPotential).Perm (other.map Edge.colPotential))
    (tight : costs chosen = rowSum chosen + colSum chosen)
    (valid : ∀ e ∈ other, e.rowPotential + e.colPotential ≤ e.cost) :
    costs chosen ≤ costs other := by
  have r : rowSum chosen = rowSum other := perm_sum rowPerm
  have c : colSum chosen = colSum other := perm_sum colPerm
  rw [tight, r, c]
  exact dual_valid other valid

-- Each alternative may have a different worst scenario. Attainment for
-- the maximizing alternative suffices for the joint regret maximum.
theorem regret_bound_attained {Scenario Alternative : Type}
    (gap : Scenario → Alternative → Int) (pairUpper : Alternative → Int) (largest : Int)
    (valid : ∀ s k, gap s k ≤ pairUpper k)
    (sharp : ∀ k, ∃ s, gap s k = pairUpper k)
    (upper : ∀ k, pairUpper k ≤ largest)
    (attains : ∃ k, pairUpper k = largest) :
    (∀ s k, gap s k ≤ largest) ∧ (∃ s k, gap s k = largest) := by
  constructor
  · intro s k
    exact Int.le_trans (valid s k) (upper k)
  · obtain ⟨k, hk⟩ := attains
    obtain ⟨s, hs⟩ := sharp k
    exact ⟨s, k, hs.trans hk⟩

theorem transfer_regret_upper (paired separate : Int) (h : paired ≤ separate)
    (cutoff : Int) (qualifies : separate ≤ cutoff) : paired ≤ cutoff :=
  Int.le_trans h qualifies

#print axioms binary_difference
#print axioms optimum_of_tight_dual
#print axioms regret_bound_attained

end LinkageAudit
