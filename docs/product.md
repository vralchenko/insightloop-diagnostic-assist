# 1. What the product is

## Who uses it

The dispatcher, while the customer is still on the phone. They have to decide three things in the next few minutes: what to tell the technician, which parts go on the van, and how urgent the visit is. The technician on site is a second user later (see "What I cut").

## How it plays out

1. **Describe.** The dispatcher opens the service case in the tool they already use. The equipment family and type come from the asset record. They type or paste what the customer says, in whatever language the customer speaks.

2. **First answer, within a second or two.** A side panel shows:
   - up to five causes, each with a probability, plus a line "something else (not seen in similar cases)" with its own probability. The list always adds up to 100%, so "we don't know" is visible, not hidden;
   - a confidence label (low / medium / high) and how many similar old cases this is based on;
   - for each cause, the parts used when it was fixed before ("CONTACTOR-M1 in 1 of 1 cases") and the old cases behind it, which can be opened;
   - a note when many similar cases ended without a confirmed cause ("23% of similar cases: no fault found, unit swap or still open"). That is a hint to try a remote check before sending someone;
   - one question to ask the customer now, with Yes / No / Don't know buttons.

3. **Narrow down.** The dispatcher asks the question and clicks the answer. The list updates at once. A question is only offered if it is expected to remove a meaningful amount of uncertainty; questions the customer already answered in their description are never asked.

4. **End.** The session ends when one of these happens:
   - the top cause reaches 60%,
   - three questions have been asked (the customer's patience is the real limit),
   - no remaining question is worth asking,
   - the dispatcher stops and decides.
   The dispatcher then clicks "use for dispatch": the causes, probabilities, answers and suggested parts go onto the work order for the technician. A short written explanation that cites the old cases arrives a few seconds later (deep path) and is attached as well.

5. **Learning loop.** When the technician closes the case, the notes and parts flow back into the corpus and are labelled overnight. A case where the real cause was outside the list is exactly the signal that a new cause exists.

The product does not decide for the dispatcher. It shows how sure it is and why, and it asks the next useful question.

## Walk-through: case C-48377

This is the output of `python -m diagnostic_assist demo --dense`. C-48377 is held out and treated as a new case; the other 21 sample cases are the history. The dispatcher's answers are simulated from what the technician later wrote.

**The call.** A customer phones about a CX-450 compressor and says, in German: *"Maschine startet nicht, keine Anzeige am Display."* (machine does not start, nothing on the display).

**First answer.** Nothing in the history is in German, but the multilingual search finds the English look-alikes:

| Probability | Cause | Based on | Parts used before |
|---|---|---|---|
| 24% | Main contactor failed | C-48211 "Unit won't start at all. No lights on the control panel." | CONTACTOR-M1 |
| 17% | Loose or corroded ground strap | C-48590 "no crank, dead panel" | none (cleaned, retorqued) |
| 14% | Battery failed | C-49040 "dead on arrival, will not power up" | BATT-95AH |
| 12% | Blocked intake screen | C-48934 (weak match on "no codes on the panel") | none |
| 6% | Compressor valve | family history only, no similar case | |
| 28% | Something else | | |

Confidence: **low**, based on about 3.6 effective similar cases. Note: 23% of the similar-case weight ended without a confirmed cause (C-49301 "won't start when cold", no fault found).

"Panel is dark" is not asked: the customer already said it.

**Question 1:** "Can you see corrosion on cable connections or pipe fittings?" The customer says no. The ground strap drops from 17% to 10%, the contactor rises to 28%.

**Question 2:** "Is the battery flat, for example no horn and no lights anywhere on the machine?" No. The battery drops to 10%, the contactor rises to 32%.

**End.** No remaining question is worth asking. Questions about noise, load or overheating are not offered at all, because the customer said the machine does not start. (The first version did ask "Does it get worse under load?" here. Technically it was the best remaining question by information gain; to a dispatcher it is nonsense, and it would cost the tool its credibility.)

**Dispatch.** The work order says: most likely main contactor (32%, confidence still low), check battery voltage and the ground strap first because they are quick checks; load CONTACTOR-M1, and BATT-95AH if available on the van. What the technician actually found: *"Kein Strom am Bedienfeld. Hauptschuetz defekt."* Main contactor, CONTACTOR-M1.

**Why the numbers are this low.** The history behind this answer is 21 cases, and every one of these causes has exactly one example. With 100,000 cases the same question would have dozens of neighbours per cause and the probabilities would move much further. I would rather show 32% marked "low confidence" than 90% that is not earned.

The same call with keyword search only (`demo` without `--dense`) puts the compressor valve on top at 55%, because "Display" also appears in two Italian and English overheating cases. That is the failure the dense channel is there to prevent.
