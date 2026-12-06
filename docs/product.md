# 1. The product

## Who uses it

The dispatcher, while the customer is on the phone. In a few minutes they decide what to tell the technician, which parts go on the van and how urgent the visit is. The technician on site is a later user (see What I cut).

## How a session goes

1. The dispatcher opens the case in the tool they already use. Family and type come from the asset record. They type what the customer says, in any language.
2. Within a second or two, a side panel shows:
   - up to five causes with a probability each, plus "something else". The list adds up to 100%, so uncertainty stays visible;
   - a confidence label (low, medium, high) and how many similar cases it rests on;
   - for each cause, the parts used when it was fixed before, and the old cases behind it, which can be opened;
   - a note when many similar cases ended without a confirmed cause. That suggests a remote check before sending someone;
   - one question for the customer, with Yes, No and Don't know.
3. The dispatcher asks and clicks. The list updates. The panel only offers questions that are expected to help, and never asks what the customer already said.
4. The session ends when the top cause reaches 60%, after three questions, when no question would help, or when the dispatcher decides. "Use for dispatch" puts the causes, answers and parts on the work order. A short explanation that cites the old cases follows a few seconds later.
5. When the technician closes the case, the notes and parts go back into the history. If the real cause was not on the list, that is how a new cause shows up.

## Walk-through: case C-48377

This is the output of `python -m diagnostic_assist demo --dense`. C-48377 is held out and treated as new, the other 21 sample cases are the history, and the dispatcher's answers are simulated from what the technician wrote later.

A customer calls about a CX-450 compressor and says, in German: "Maschine startet nicht, keine Anzeige am Display." (It does not start, nothing on the display.)

The history has no German cases, but the multilingual search finds English ones:

| Probability | Cause | Similar case | Parts used |
|---|---|---|---|
| 24% | Main contactor failed | C-48211 "Unit won't start at all. No lights on the control panel." | CONTACTOR-M1 |
| 17% | Loose or corroded ground strap | C-48590 "no crank, dead panel" | none |
| 14% | Battery failed | C-49040 "dead on arrival, will not power up" | BATT-95AH |
| 12% | Blocked intake screen | C-48934, a weak match | none |
| 6% | Compressor valve | family history only | |
| 28% | Something else | | |

Confidence is low: about 3.6 effective similar cases. 23% of the similar-case weight ended without a confirmed cause (C-49301, "won't start when cold", no fault found). The panel is not asked about, because the customer already said it is dark.

Question 1: "Can you see corrosion on cable connections or pipe fittings?" No. The ground strap drops from 17% to 10%, the contactor rises to 28%.

Question 2: "Is the battery flat, for example no horn and no lights anywhere on the machine?" No. The battery drops to 10%, the contactor rises to 32%.

After that no question is worth asking. Questions about noise, load and temperature are not offered, because the machine does not start. An earlier version asked "Does it get worse under load?" at this point.

The work order says: most likely the main contactor (32%, low confidence); check battery voltage and the ground strap first, both are quick; load CONTACTOR-M1, and BATT-95AH if the van has one. The technician found "Kein Strom am Bedienfeld. Hauptschuetz defekt.": the main contactor, CONTACTOR-M1.

The probabilities are low because each cause has one example among 21 cases. With 100,000 cases there would be dozens per cause. With this little data, 32% at low confidence is what the evidence supports.

With keyword search only (`demo` without `--dense`), the compressor valve comes first at 55%, because two overheating cases also contain the word "display".
