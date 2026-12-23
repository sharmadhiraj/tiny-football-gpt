# How it works

The whole project is one idea: **read some text, guess the next word, correct yourself, repeat.**

    matches.txt  ->  numbers  ->  guess the next word  ->  measure the mistake  ->  adjust  ->  repeat 5,000 times

## 1. The text ([matches.txt](../data/matches.txt))

1,900 real matches, each with its line-ups and events:

    Premier League 2025/26 | Arsenal v Spurs
    Arsenal: Raya, Timber, Saliba, Hincapié, Calafiori, Zubimendi, Rice, Saka, Eze, Trossard, Merino
    Spurs: Vicario, Danso, Romero, van de Ven, Spence, João Palhinha, Bentancur, Udogie, Kudus, Odobert, Richarlison
    3' Arsenal shot saved: Rice
    36' GOAL! Arsenal [1]-0 Spurs. Arsenal go ahead through Trossard, set up by Merino

190 of them are hidden from the model, to test whether it learned or only memorised.

## 2. Words become numbers ([text.py](../model/text.py))

A model can only do maths, so each of the 1,473 different words and signs gets a number: ` Arsenal` is 86, ` Saka` is 1021.

## 3. The exercise

The answer is already in the text, one word ahead. After `Gabriel` comes `Martinelli` 379 times, `Jesus` 290 times and
`Magalhães` 255 times. So the model does not learn one answer, it learns how likely every word is.

## 4. The model ([gpt.py](../model/gpt.py))

2 million numbers, random at the start:

| Part | What it does | Numbers |
|---|---|---|
| Word table | Holds 192 numbers for each word | 282,816 |
| 4 layers | Work out what the earlier words mean for the next one | 1,779,456 |
| Final step | Compares the result with the word table to score every next word | 1,857 |

Each layer does two things:

- **Attention: look back.** To write a score, the model must find the last score. Each word asks a question (query), every
  earlier word offers a label (key) and some content (value). Where question and label fit, the content is collected.
- **Think:** each word works on what it just collected.

## 5. Learning ([train.py](../model/train.py))

One step, repeated 5,000 times:

1. Take 8 real matches and 8 practice matches, and guess every next word.
2. Measure the mistake as one number, the **loss**. A blind guess scores 7.3, the finished model about 0.8 on hidden
   matches.
3. Nudge each of the 2 million numbers a tiny bit in the direction that makes the loss smaller.

## 6. Practice matches ([practice.py](../model/practice.py))

A practice match is a real match with random teams and players swapped in:

    Practice match | Arsenal v Chelsea
    10' GOAL! Arsenal [1]-0 Chelsea. Arsenal go ahead through Cork

Remembering is useless here, because the names change every time. Real matches teach who plays for whom, practice matches
teach the rules. The random line-ups are not graded, as there is nothing to learn from guessing them.

## 7. Writing a match ([generate.py](../model/generate.py))

We give it the first line. It gives every word a probability, we pick one by weighted chance, add it to the text and ask
again, until it writes the end mark. That is why the same fixture gives a new match each time.

There is no score counter and no rule book.

## 8. Checking it ([check.py](../model/check.py))

The loss does not say whether a match makes sense. So we let the model invent 190 matches and check each one by rules: do
the goals add up, do the minutes run in order, did the scorer play?

## How it learned to keep score

The first versions wrote nice matches, but the score added up in only 1 of 4 or fewer. The model could count. It could
not tell which team had just scored. Three changes together fixed it:

1. **Order.** The score comes first, with the scoring side in brackets, as live tickers do. A GPT writes from left to
   right and cannot plan ahead, so the easy choice has to come first.
2. **Practice matches.** They stop it from memorising.
3. **One word table** for reading and writing, as in GPT-2. Before, it had to learn every word twice.

More careful picking when writing (temperature 0.65 instead of 0.8) then took it from 83% to 89%. The price is slightly
fewer goals than in real football: 2.6 per match instead of 2.9.

## What it cannot do

It cannot look a player up in the line-up. It mostly remembers who plays for whom, so a player can appear twice or come on
when already playing. Longer practice, shirt numbers and a bigger word table did not solve it.
