import Std

/-!
Fresh checks of the current paper's model-distance definition and fixed queue.
This file uses Lean's bundled standard library and is independent of the
earlier mathlib proof project. No environment dynamics, learned
success probability, or stochastic hitting-time theorem is assumed proved here.
-/
set_option autoImplicit false

namespace PaperTheoryCheck

variable {S A : Type}

def run (transition : S → A → S) : S → List A → S
  | s, [] => s
  | s, a :: tail => run transition (transition s a) tail

def legal (transition : S → A → S) (allowed : S → A → Prop) : S → List A → Prop
  | _, [] => True
  | s, a :: tail => allowed s a ∧ legal transition allowed (transition s a) tail

def solves (transition : S → A → S) (allowed : S → A → Prop)
    (goal : S → Prop) (s : S) (plan : List A) : Prop :=
  legal transition allowed s plan ∧ goal (run transition s plan)

def shortest (transition : S → A → S) (allowed : S → A → Prop)
    (goal : S → Prop) (s : S) (plan : List A) : Prop :=
  solves transition allowed goal s plan ∧
  ∀ other, solves transition allowed goal s other → plan.length ≤ other.length

theorem natural_minimum (p : Nat → Prop) (exists_value : ∃ n, p n) :
    ∃ n, p n ∧ ∀ m, p m → n ≤ m := by
  classical
  have by_bound : ∀ n, p n → ∃ k, p k ∧ ∀ m, p m → k ≤ m := by
    intro n
    induction n using Nat.strongRecOn with
    | ind n ih =>
      intro hn
      by_cases smaller : ∃ m, m < n ∧ p m
      · obtain ⟨m, hm, hpm⟩ := smaller
        exact ih m hm hpm
      · refine ⟨n, hn, ?_⟩
        intro m hm
        by_cases h : n ≤ m
        · exact h
        · exact False.elim (smaller ⟨m, by omega, hm⟩)
  obtain ⟨n, hn⟩ := exists_value
  exact by_bound n hn

theorem reachable_has_shortest (transition : S → A → S)
    (allowed : S → A → Prop) (goal : S → Prop) (s : S)
    (reachable : ∃ plan, solves transition allowed goal s plan) :
    ∃ plan, shortest transition allowed goal s plan := by
  obtain ⟨n, ⟨plan, hp, hn⟩, hmin⟩ := natural_minimum
    (fun n => ∃ plan, solves transition allowed goal s plan ∧ plan.length = n)
    (by obtain ⟨plan, hp⟩ := reachable; exact ⟨plan.length, plan, hp, rfl⟩)
  refine ⟨plan, hp, ?_⟩
  intro other ho
  rw [hn]
  exact hmin other.length ⟨other, ho, rfl⟩

noncomputable def distance (transition : S → A → S)
    (allowed : S → A → Prop) (goal : S → Prop) (s : S) : Option Nat := by
  classical
  exact if reachable : ∃ plan, solves transition allowed goal s plan then
    some (Classical.choose (reachable_has_shortest transition allowed goal s reachable)).length
  else none

theorem distance_of_shortest (transition : S → A → S)
    (allowed : S → A → Prop) (goal : S → Prop) (s : S) (plan : List A)
    (hp : shortest transition allowed goal s plan) :
    distance transition allowed goal s = some plan.length := by
  classical
  have reachable : ∃ p, solves transition allowed goal s p := ⟨plan, hp.1⟩
  simp only [distance, dite_eq_left reachable]
  have hc := Classical.choose_spec (reachable_has_shortest transition allowed goal s reachable)
  exact congrArg some (Nat.le_antisymm (hc.2 plan hp.1) (hp.2 _ hc.1))

theorem distance_none_iff (transition : S → A → S)
    (allowed : S → A → Prop) (goal : S → Prop) (s : S) :
    distance transition allowed goal s = none ↔
      ¬ ∃ plan, solves transition allowed goal s plan := by
  classical
  unfold distance
  split <;> simp_all

theorem distance_zero_iff_goal (transition : S → A → S)
    (allowed : S → A → Prop) (goal : S → Prop) (s : S) :
    distance transition allowed goal s = some 0 ↔ goal s := by
  classical
  constructor
  · intro h
    unfold distance at h
    split at h
    · rename_i reachable
      have hp := Classical.choose_spec
        (reachable_has_shortest transition allowed goal s reachable)
      have hz : (Classical.choose
        (reachable_has_shortest transition allowed goal s reachable)).length = 0 :=
        Option.some.inj h
      have hempty := List.length_eq_zero_iff.mp hz
      have hit := hp.1.2
      simpa [hempty, run] using hit
    · contradiction
  · intro hg
    have hp : shortest transition allowed goal s [] := by
      refine ⟨⟨True.intro, hg⟩, ?_⟩
      intro other _
      exact Nat.zero_le other.length
    exact distance_of_shortest transition allowed goal s [] hp

theorem shortest_tail (transition : S → A → S)
    (allowed : S → A → Prop) (goal : S → Prop) (s : S) (a : A) (tail : List A)
    (hp : shortest transition allowed goal s (a :: tail)) :
    shortest transition allowed goal (transition s a) tail := by
  refine ⟨⟨hp.1.1.2, hp.1.2⟩, ?_⟩
  intro other ho
  have bound := hp.2 (a :: other) ⟨⟨hp.1.1.1, ho.1⟩, ho.2⟩
  simpa using bound

theorem shortest_step_distance (transition : S → A → S)
    (allowed : S → A → Prop) (goal : S → Prop) (s : S) (a : A) (tail : List A)
    (hp : shortest transition allowed goal s (a :: tail)) :
    distance transition allowed goal s = some (tail.length + 1) ∧
    distance transition allowed goal (transition s a) = some tail.length := by
  exact ⟨distance_of_shortest transition allowed goal s (a :: tail) hp,
    distance_of_shortest transition allowed goal (transition s a) tail
      (shortest_tail transition allowed goal s a tail hp)⟩

def bitWeight : List Bool → Nat
  | [] => 0
  | b :: tail => (if b then 1 else 0) + bitWeight tail

def bitXor : List Bool → List Bool → List Bool
  | x :: xs, y :: ys => Bool.xor x y :: bitXor xs ys
  | _, _ => []

def bitOverlap : List Bool → List Bool → Nat
  | x :: xs, y :: ys => (if x && y then 1 else 0) + bitOverlap xs ys
  | _, _ => 0

theorem observed_gain_identity (x v : List Bool) (hlen : x.length = v.length) :
    (bitWeight x : Int) - (bitWeight (bitXor x v) : Int) =
      2 * (bitOverlap x v : Int) - (bitWeight v : Int) := by
  induction x generalizing v with
  | nil =>
    cases v with
    | nil => rfl
    | cons y ys => simp at hlen
  | cons a xs ih =>
    cases v with
    | nil => simp at hlen
    | cons b ys =>
      have htail : xs.length = ys.length := by simpa using hlen
      have tail_gain := ih ys htail
      cases a <;> cases b <;>
        simp [bitWeight, bitXor, bitOverlap] at * <;> omega

inductive ParityMatches : List Nat → List Bool → Prop where
  | nil : ParityMatches [] []
  | cons {k : Nat} {b : Bool} {ks : List Nat} {bs : List Bool}
      (head : k % 2 = if b then 1 else 0) (tail : ParityMatches ks bs) :
      ParityMatches (k :: ks) (b :: bs)

theorem parity_count_lower_bound (counts : List Nat) (bits : List Bool)
    (parity : ParityMatches counts bits) :
    bitWeight bits ≤ counts.sum := by
  induction parity with
  | nil => simp [bitWeight]
  | @cons k b ks bs hk _ ih =>
    cases b <;> simp [bitWeight] at hk ⊢ <;> omega

theorem shortest_counts_use_each_once (counts : List Nat) (bits : List Bool)
    (parity : ParityMatches counts bits) (attains : counts.sum = bitWeight bits) :
    counts = bits.map (fun b => if b then 1 else 0) := by
  induction parity with
  | nil => rfl
  | @cons k b ks bs hk ht ih =>
    have bound := parity_count_lower_bound ks bs ht
    cases b <;> simp [bitWeight] at hk attains ⊢
    · have hzero : k = 0 := by omega
      have hrest : ks.sum = bitWeight bs := by omega
      exact ⟨hzero, ih hrest⟩
    · have hone : k = 1 := by omega
      have hrest : ks.sum = bitWeight bs := by omega
      exact ⟨hone, ih hrest⟩

theorem once_each_attains_count_bound (bits : List Bool) :
    ParityMatches (bits.map (fun b => if b then 1 else 0)) bits ∧
    (bits.map (fun b => if b then 1 else 0)).sum = bitWeight bits := by
  induction bits with
  | nil => exact ⟨ParityMatches.nil, rfl⟩
  | cons b tail ih =>
    cases b <;>
      exact ⟨ParityMatches.cons (by decide) ih.1, by simpa [bitWeight] using ih.2⟩

def queueRun {α : Type} : Nat → List α → List α × List α
  | 0, queue => ([], queue)
  | _ + 1, [] => ([], [])
  | n + 1, head :: tail =>
    let result := queueRun n (tail ++ [head])
    (head :: result.1, result.2)

theorem queue_prefix {α : Type} (front back : List α) :
    queueRun front.length (front ++ back) = (front, back ++ front) := by
  induction front generalizing back with
  | nil => simp [queueRun]
  | cons a tail ih =>
    simp only [List.length_cons, List.cons_append, queueRun]
    rw [List.append_assoc, ih]
    simp [List.append_assoc]

theorem full_queue_rotation {α : Type} (queue : List α) :
    queueRun queue.length queue = (queue, queue) := by
  simpa using queue_prefix queue []

theorem full_queue_coverage {α : Type} (queue : List α) (unique : queue.Nodup) :
    (queueRun queue.length queue).1.Nodup ∧
    (∀ a, a ∈ (queueRun queue.length queue).1 ↔ a ∈ queue) ∧
    (queueRun queue.length queue).2 = queue := by
  rw [full_queue_rotation]
  exact ⟨unique, fun _ => Iff.rfl, rfl⟩

theorem complete_action_sum (costs : List Nat) (limit : Nat)
    (bounded : ∀ cost ∈ costs, cost ≤ limit) :
    costs.sum ≤ costs.length * limit := by
  induction costs with
  | nil => simp
  | cons a tail ih =>
    have ha := bounded a (by simp)
    have ht := ih (fun c hc => bounded c (by simp [hc]))
    simp only [List.sum_cons, List.length_cons, Nat.add_mul, Nat.one_mul]
    omega

theorem fixed_queue_action_bound {α : Type} (queue : List α)
    (costs : List Nat) (optionLimit : Nat)
    (one_per_request : costs.length = (queueRun queue.length queue).1.length)
    (bounded : ∀ cost ∈ costs, cost ≤ optionLimit + 1) :
    costs.sum ≤ queue.length * (optionLimit + 1) := by
  have bound := complete_action_sum costs (optionLimit + 1) bounded
  rw [full_queue_rotation] at one_per_request
  simpa [one_per_request] using bound

/-- The first physical goal hit precedes any goal-reaching request boundary.
The boundary clock starts at reset and sums all request actions. Intermediate
semantic changes are unrestricted; only the endpoint must satisfy the goal. -/
theorem first_goal_time_bound (goalAt : Nat → Prop) (firstHit : Nat)
    (costs : List Nat) (requests limit : Nat)
    (first : goalAt firstHit ∧ ∀ t, goalAt t → firstHit ≤ t)
    (goalAtBoundary : goalAt costs.sum)
    (complete_request_count : costs.length = requests)
    (bounded : ∀ cost ∈ costs, cost ≤ limit) :
    firstHit ≤ limit * requests := by
  have before := first.2 costs.sum goalAtBoundary
  have length_bound := complete_action_sum costs limit bounded
  rw [complete_request_count, Nat.mul_comm requests limit] at length_bound
  exact Nat.le_trans before length_bound

theorem valid_endpoint_gain_adds (before middle after : Int) :
    before - after = (before - middle) + (middle - after) := by omega

def gainSum (value : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => gainSum value n + (value n - value (n + 1))

theorem observed_gains_telescope (value : Nat → Int) (n : Nat) :
    gainSum value n = value 0 - value n := by
  induction n with
  | zero => simp [gainSum]
  | succ n ih => simp only [gainSum, ih]; omega

end PaperTheoryCheck

#print axioms PaperTheoryCheck.reachable_has_shortest
#print axioms PaperTheoryCheck.distance_none_iff
#print axioms PaperTheoryCheck.distance_zero_iff_goal
#print axioms PaperTheoryCheck.shortest_step_distance
#print axioms PaperTheoryCheck.observed_gain_identity
#print axioms PaperTheoryCheck.parity_count_lower_bound
#print axioms PaperTheoryCheck.shortest_counts_use_each_once
#print axioms PaperTheoryCheck.once_each_attains_count_bound
#print axioms PaperTheoryCheck.full_queue_coverage
#print axioms PaperTheoryCheck.fixed_queue_action_bound
#print axioms PaperTheoryCheck.first_goal_time_bound
#print axioms PaperTheoryCheck.observed_gains_telescope
