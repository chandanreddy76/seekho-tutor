# 5-minute demo plan

Record your screen. Use real handwritten photos (pen on ruled paper, good light, page flat).
Keep each student under ~2 minutes. Say out loud what the AI is doing and why.

## 0:00 – 0:30  Intro
"Most AI tools print a perfect solution. Red Pen reads the student's own working, finds the first
line that breaks using SymPy, and teaches without giving the answer."

## 0:30 – 2:30  Student 1 – quick learner (Problem A: 2(x+3) = 12)
Photo of the question + photo of working: `2x + 3 = 12`, `2x = 9`, `x = 9/2`.
1. Show the transcription step; point out the confidence rule (mention you'd be asked to confirm unclear handwriting).
2. Red box + red wavy line on line 1. Click "Yes, help me find the slip".
3. Tutor gives ONE nudge (rung 0). Reply: "oh I need to multiply the 3 by 2 as well".
4. Tutor asks you to rewrite the line. Type `2x + 6 = 12` -> SymPy accepts it.
5. Type `2x = 6`, then `x = 3` -> "Solved", summary shows help level = Nudge.

## 2:30 – 4:30  Student 2 – confused learner (Problem B: x^2 - 5x + 6 = 0)
Working: `(x-2)(x-3)=0`, `x = 2 or x = -3`  (sign error when reading roots).
1. Error lands on line 2 only (line 1 is right) - point out "first broken line".
2. Reply "I don't get it" -> help level moves down a rung, tutor switches to simpler mode.
3. Reply "can you show an example" -> picture/number substitution.
4. Type a wrong line (e.g. `x = -2 or x = -3`) -> SymPy rejects it, the tutor doesn't say why, and offers a
   smaller step. Then type the right roots `x = 2 or x = 3`.
5. Summary shows a higher help level. Same engine, different path.

## 4:30 – 5:00  Wrap-up
Show the repo, the tests (`pytest`), and the one-line design idea: "LLM reads and talks, SymPy judges."
