# How it works

The whole project is one idea: **read some text, guess the next character, correct yourself, repeat.** Nobody tells the
model what a goal, a team or a score is.

    matches.txt  ->  numbers  ->  guess the next character  ->  measure the mistake  ->  adjust  ->  repeat 5,000 times

## 1. The text ([matches.txt](../data/matches.txt))

1,900 real matches, written like this:

    Premier League 2021/22 | Chelsea v Arsenal
    13' GOAL! Nketiah opens the scoring for Arsenal. 0-1
    17' GOAL! Werner makes it all square for Chelsea. 1-1

We hide 190 of them. The model never trains on those, so they show whether it learned or only memorised.

## 2. Characters become numbers ([text.py](../model/text.py))

A model can only do maths, so each of the 101 different characters gets a number:

    S a k a  ->  41 49 59 49

## 3. The exercise ([text.py](../model/text.py))

The answer to every question is already in the text, one character ahead. One word gives several exercises:

    S    ->  a
    Sa   ->  k
    Sak  ->  a

In our text `Sak` is followed by `a` 305 times (Saka) and by `y` 9 times. So a good answer is not "always a" but
"almost surely a, sometimes y". That is what the model gives: a probability for every possible next character.

## 4. The model ([gpt.py](../model/gpt.py))

2.1 million numbers, random at the start. Text passes through them in this order:

| Part | Question it answers | Numbers |
|---|---|---|
| Character | Which character is this? | 19,392 |
| Position | Where in the match is it? | 294,912 |
| 4 layers | What do the earlier characters tell me? | 1,779,456 |
| Scores | So which character comes next? | 19,877 |

Each layer does two things:

- **Attention: look back.** To write the score after a goal, the model must find the last score and who just scored. Each
  character asks a question (query), every earlier character offers a label (key) and some content (value). Where question
  and label fit, the content is collected. It can only look back, never ahead, or it would see the answer.
- **Think:** each character works on what it just collected.

Six attention heads look back at the same time, so each is free to look for something different.

## 5. Learning ([train.py](../model/train.py))

One step, repeated 5,000 times:

1. Take 8 matches and guess every next character.
2. Measure the mistake as one number, the **loss**. A blind guess among 101 characters scores 4.6. Lower is better.
3. Work out, for each of the 2.1 million numbers, which way to nudge it to make the loss smaller.
4. Nudge them all a tiny bit.

Every 100 steps we also measure the loss on the hidden matches. If the training loss keeps falling while the hidden one
rises, the model has started to memorise. We keep the version that did best on the hidden matches.

## 6. Writing a match ([generate.py](../model/generate.py))

We give it the first line and let it continue:

1. It gives every character a probability.
2. We pick one by weighted chance, so the same fixture gives a new match each time.
3. The character is added to the text, and it guesses again, until it writes the end mark.

There is no separate score calculation and no rule book. If the final score fits the goals, it learned to do that.

## What it is not

- Not a prediction. It writes what matches look like, it does not know who will win.
- Not ChatGPT. The basic idea is the same, but it is far smaller and only ever read football highlights.
