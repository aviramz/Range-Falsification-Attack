# Visual simulations

Four interactive 3-D replays show what the tables of the paper summarize. They are drawn from recorded runs, not staged.
In each one a drone of the swarm lies, and a caption box tells what happens. Each replay shows a single run; the
conclusions of the paper rest on many runs. All runs are simulated.

**To open them,** download the repository (*Code > Download ZIP*) and open `visualizations/index.html` in a browser.
The pages are self-contained and work offline. (GitHub itself shows only the source of an HTML file.)

Controls: drag to rotate, wheel to zoom, space to play or pause, arrows to step.

## R1. One drone lies. The formation breaks.
![Six drones: the liar D2 is drawn away from where it claims to be, until D1 nearly hits it](r1_one_liar_breaks_the_formation.gif)

Six drones hold a ring and know each other's place only from distances. D2 reports distances that belong to a place
moving away from its true position (dashed red circle). The others steer by it, and the ring deforms. After about 29 s,
D1 comes within 0.18 m of D2, while the reported distance between the two stays above 1 m. A green arrow is an
accusation of D2. Nobody acts on the accusations in this experiment.

`r1_one_liar_breaks_the_formation.html` · *Crazyflie firmware in CrazySim, fictitious-point attack, seed 5*

## R2. The perfect lie: every distance agrees.
![Twelve drones: all distances to D2 point to the same false place](r2_the_lie_that_fits_the_geometry.gif)

D2 shifts all of its distances so that they fit one false place 1.5 m away. No distance contradicts another, so a check
of the geometry sees nothing. Only one of the eleven other drones accuses D2, about 20 s after the lie starts.

`r2_the_lie_that_fits_the_geometry.html` · *Crazyflie firmware in CrazySim, smart fictitious-point attack, seed 1.
The replay starts 10 s before the lie; the take-off is left out.*

## R3. Who accuses whom?
![Fifteen drones: green arrows accuse the liar, orange arrows accuse honest drones](r3_who_accuses_whom.gif)

Every arrow is an accusation: green against the liar, orange against an honest drone. A thick arrow is a drone's first
accusation. A switch compares the reference detector with the same detector without evidence from Layer 1. Over 20 runs,
64% (reference) and 98% (without Layer 1) of the first accusations are correct.

`r3_who_accuses_whom.html` · *Distance-level simulator, staircase attack on three drones, seed 1*

## R4. No distance is false. One witness lies.
![Fifteen drones: one lying witness makes all honest drones accuse each other](r4_one_lying_witness.gif)

A known weakness of the design. All distances are true, but D2 adds 4 m whenever it reports a measurement of two others
as their witness. Each drone of the pair trusts itself and blames the other, until every honest drone accuses every
other. A switch shows the same run with honest witnesses: nobody is accused.

`r4_one_lying_witness.html` · *Distance-level simulator without attack, seed 1, one witness per measurement*

## Rebuild the pages

    pip install numpy
    python make_replays.py      # fills viewer.html with the recorded runs in data/
