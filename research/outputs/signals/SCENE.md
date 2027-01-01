# The 360 degree view as a vector

Every home's stored view (120 directions, seven distance bands, upstairs and garden) boiled down to 56 numbers, each view turned so its main outlook is in the middle
(`research/src/scene.py`, 26 million homes in five minutes). Tested on homes in 10 km squares the model had not seen, always beside a placebo: the view of a different home in
the same postcode district. Written 1 January 2027.

| Question | Without | With the home's own view | With another home's view |
|---|---|---|---|
| Price, 400,000 sales: average miss | 18.19% | 18.20% | 18.33% |
| Same, view added as a small second step | 18.19% | 18.32% | 18.34% |
| Resale price, 400,000 second sales | 12.22% | 12.27% | 12.32% |
| Sale timing, best tenth against average, 2.6 million homes | 1.698 | 1.683 | 1.673 |

- **Price: no gain.** A home's own view beats a stranger's by 0.13 points (95% range 0.33 better to 0.01 worse) in the first test and by 0.01 to 0.02 in the second, so the vector does hold something true
  about the home. It adds nothing to the 59 facts on views, light, plot and place the price model already holds.
- **Timing: no gain.** The own view is no better than the stranger's (0.011, range -0.007 to 0.028), nor for owners of 10 to 19 years once read as one of several splits. Left out of the live score.
- **Likeness: a small gain.** With three examples, the view part picks a street of the same name over a random home 63.0% of the time with the vectors and 61.8% without; all parts together 67.9% against 67.7%.
  On the user's four places (each found from the other three) Fort House moves from the top 0.19% to the top 0.04%; Trelissick and Cotehele get worse. Kept in the search.
- **A neural network** taught to tell street names apart from the raw scene (`scene_learn.py`) does better on unseen names, view alone (60.3% against 57.6%), and worse on Fort House and Restronguet. Not used.

The drawings are made from the same stored layers in the browser (`web/view_draw.js`), about 270 bytes a home.
