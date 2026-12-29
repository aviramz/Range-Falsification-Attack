# Visualized runs

Four short videos show what the tables of the paper summarize. They are drawn from recorded runs, not staged.
Each one shows a single run; the conclusions of the paper rest on many runs. All runs are simulated.

Click a picture for the full-quality video (MP4, 1280 x 720).

## 1. One drone lies. The formation breaks.
[![Six drones: the attacker's false position deforms the ring until D1 and D2 nearly touch](1_one_liar_breaks_the_formation.gif)](1_one_liar_breaks_the_formation.mp4)

Six drones hold a ring and know each other's place only from distances. D2 reports distances that belong to a
point drifting away from its true position. The others steer by them, and the ring deforms. After 29 s, D1 comes
within 0.18 m of D2, while the reported distance between the two stays above 1 m. A green circle marks a drone
that has accused D2. Nothing is done with the accusations in this experiment.

*Flight with Crazyflie firmware in CrazySim, fictitious-point attack, seed 5.*

## 2. The perfect lie: every distance agrees.
[![Twelve drones: all distances to D2 point to the same false position](2_the_lie_that_fits_the_geometry.gif)](2_the_lie_that_fits_the_geometry.mp4)

D2 shifts all of its distances so that they fit one false position 1.5 m away. No distance contradicts another, so
a check of the geometry sees nothing. Only one of the eleven other drones names D2, about 20 s after the lie starts.

*Flight with Crazyflie firmware in CrazySim, smart fictitious-point attack, seed 1.*

## 3. Noticing a lie is one thing. Blaming the right drone is another.
[![Fifteen drones: green arrows accuse the liar, orange arrows accuse honest drones](3_who_accuses_whom.gif)](3_who_accuses_whom.mp4)

Every arrow is an accusation: green against the liar, orange against an honest drone. A thick arrow is a drone's
first accusation. Left: the reference detector. Right: the same run without evidence from Layer 1. Over 20 runs,
64% (left) and 98% (right) of the first accusations are correct.

*Distance-level simulator, default staircase attack on three drones, seed 1.*

## 4. No distance is false. One witness lies.
[![Fifteen drones: one lying witness makes all honest drones accuse each other](4_one_lying_witness.gif)](4_one_lying_witness.mp4)

A known weakness of the design. All distances are true, but D2 adds 4 m whenever it confirms a measurement of two
others. Each drone of the pair trusts itself and blames the other, until every honest drone accuses every other.

*Distance-level simulator without attack, seed 1, one witness per measurement.*

## Rebuild the videos

    pip install numpy matplotlib      # ffmpeg is also needed
    python make_videos.py             # all four, or a number from 1 to 4

`data/` holds the small extracts of the recorded runs that the videos use.
