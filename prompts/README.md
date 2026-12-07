# Judge prompts

The four prompts the judge used to label posts, copied verbatim from Supplementary Note 3.2–3.5 of the paper (line breaks and blank lines as printed there, without the page's line wrapping).

The judge was GPT-4.1. It rated each construct with a separate prompt, ran at the model's default sampling settings and returned one category per post (Methods 2.2; Supplementary Note 3.1). It read each post's text: the post's text on X and Bluesky, the caption on Instagram. Images and video were not read. The reactivity prompt also reads the post's platform and post type: `{platform}`, `{tweet_type}` and `{text}` are replaced by each post's platform, post type and text. Only the reactivity prompt has placeholders. The paper does not show how posts were added to the other three; as their own text says, the political-relevance and self-presentation prompts receive several posts at a time (numbered, for political relevance) and return a JSON array with one rating per post.

| File | Construct | Supplementary Note | Scale, and how it is collapsed |
| --- | --- | --- | --- |
| [`emotion.txt`](emotion.txt) | Emotion | 3.2 | 7 classes → 4: anger, happiness, another emotion (sadness, fear, disgust and surprise) and none (neutral) |
| [`political_relevance.txt`](political_relevance.txt) | Political relevance | 3.3 | Binary |
| [`reactivity.txt`](reactivity.txt) | Reactivity | 3.4 (final version) | 0 / 1 / 2: 1 (ambiguous) and 2 both count as directed |
| [`self_presentation.txt`](self_presentation.txt) | Self-presentation | 3.5 | 0 / 1 / 2: 1 (ambiguous) and 2 both count as present |

The "ambiguous" reactivity and self-presentation ratings (1) were under 10% of posts, and counting them as absent did not change the results (Methods 2.2). The released labels already count ambiguous as present, so the share of ambiguous ratings and that check cannot be rebuilt from them. The matched-topic corpus also reports the four non-focal emotions separately (Supplementary Table 1).

The emotion, reactivity and self-presentation prompts were developed in iterative rounds against hand labels and validated against panels of five human raters (Methods 2.2). The political-relevance prompt was used as first written and was not validated against human raters.

The self-presentation prompt counts statements of personal feeling (for example, "I'm proud") as self-presentation. Removing that rule changed about 5% of the self-presentation labels in a random sample of 5,000 posts, a share similar to that changed by running the unchanged prompt a second time (Supplementary Note 3).
