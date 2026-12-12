# StyleMatch: Visual Similarity and Outfit Compatibility for Fashion Recommendation

Team StyleMatch: Ayansola Akanmu, Yuzuru Terunuma
SIADS 699 Capstone, University of Michigan School of Information

## 1. Project Statement

Anyone shopping for clothes runs into a couple of different challenges that most fashion recommendation tools treat as one. Sometimes you see a garment, on TV, on a friend, somewhere online, and just want to find something similar to it. Other times the problem is different: you already own a piece and want to find things that go with it, even when they do not look alike at all, common enough a problem that people who can afford it just hire a stylist to solve it for them. A patterned skirt and a plain blouse share almost nothing visually, but they can still make a good outfit. Pinterest's own "Shop the Look" feature popularized the first; their "Complete the Look" work (Kim & Li, 2019) tackles the second, the same outfit-compatibility problem Vasileva et al. (2018) also address, through a different mechanism. StyleMatch builds both, as two separate engines.

The people we think would be the target audience for a production-grade version of this are an independent or small-scale fashion designer or stylist who wants a lightweight, transparent reference tool, and an everyday user who just wants a second opinion on whether something works, without hiring a stylist. In both cases the tool is meant to narrow down options, not replace judgment. Our own demo app lets you try this directly: upload a garment, and the similarity engine returns visually similar alternatives to source, or the compatibility engine returns items that would pair well with it, each shown with a numeric score the user can weigh for themselves. A designer could use the similarity results as a quick way to find style-adjacent pieces when sourcing for a client, and the compatibility results as a starting point for outfit pairings to react to and refine, not a final answer.

Our core research question going in was whether training these two engines completely independently, each fine-tuning its own copy of a pretrained backbone rather than sharing one jointly-trained backbone the way Vasileva et al.'s architecture does, holds up against their published numbers on the same benchmark tasks. A second question, which only came up once both engines were built, was whether that independence itself buys anything over just chaining one engine's embeddings into the other. We ran that comparison directly (see Technical Depth below). As a stretch goal, we also asked whether either engine generalizes to underrepresented styles (for example: African attire such as Agbada, Gele, and Ankara-style prints), given that both DeepFashion and Polyvore Outfits are overwhelmingly Western-centric in their source imagery.

## 2. Context

This project builds on four main sources. Pinterest's "Shop the Look" and "Complete the Look" (Kim & Li, 2019) establish visual similarity and outfit compatibility as a live industry concern, not just an academic one. Vasileva et al. (2018) define the compatibility benchmark we evaluate against directly. Liu et al. (2016) is the source of our similarity engine's training data, DeepFashion. Lones (2024) informs our evaluation discipline, particularly holding out test sets until a single final evaluation. Oyewusi et al. (2021) supplies AFRIFASHION1600, used for our African-garment stretch goal. Full citations for all five are in References below; Vasileva et al.'s released-checkpoint numbers (Technical Depth) were verified directly against their GitHub repository rather than taken secondhand.

## 3. Methodology

**Datasets.** The similarity engine trains on DeepFashion's Category and Attribute Prediction subset (Liu et al., 2016), restricted to 21 of the 46 qualifying categories, the ones with at least 1,000 images each, 38,889 images in our evaluation scope. This threshold was itself chosen by sweeping it as a hyperparameter, alongside no threshold at all and a lower one: categories below it were too thin to form stable training batches or trustworthy per-category evaluation samples, and dropping them measurably improved results at every threshold we tried.

![Figure 1: DeepFashion category sizes, real image counts per category, showing why training was restricted to the 21 categories with at least 1,000 images each](figures/01_category_distribution.png)

_Figure 1. Real image counts per DeepFashion category (train split, 46 categories qualifying with at least 4 images). Range: 11 to 52,138 images. The 21 categories with at least 1,000 images were kept for training and evaluation; the rest were dropped, a threshold chosen by sweeping it as a hyperparameter, not picked upfront._

The compatibility engine trains on Polyvore Outfits (Vasileva et al., 2018): 251,008 unique items across 53,306 / 5,000 / 5,000 train/validation/test outfits, using the dataset's official nondisjoint split so our numbers are directly comparable to the paper's own. Both datasets are non-commercial, academic-research-use only, and neither may be redistributed as raw images, which is why our demo app (Technical Depth, Appendix B) only runs locally rather than as a hosted link. As a stretch goal we also used AFRIFASHION1600 (Oyewusi et al., 2021), a small, 1,600-image, 8-class dataset of African traditional garments. We did not train or fine-tune either engine on it; we used our already-trained models to embed it into demo catalogs for the African stretch tab, with a one-time 10%-per-class holdout split kept separate for informal testing.

**Architecture.** Both engines fine-tune their own independent copy of Marqo-FashionCLIP's visual backbone, a CLIP-family vision transformer pretrained on fashion imagery specifically rather than general web images, with the earlier transformer blocks frozen and the later ones, plus a newly added projection head (256-dimensional output, fixed throughout, never itself a tuning target), trained for each engine's own task. Neither engine ever sees or updates the other's weights during normal training. We did run one additional experiment that deliberately breaks this independence to see whether it would have helped (see Technical Depth below).

**Similarity engine.** Trained with triplet loss. Since DeepFashion's attribute labels do not give us a direct pairwise "these two are similar" signal, we built a graded, four-tier attribute-aware triplet miner: same category with two or more shared attributes, same category with exactly one, same category with none, and different category, in that order of closeness. Real attribute overlap is sparse: among same-category pairs (averaged across the 21 qualifying categories), about 83% share zero attributes, 15% share exactly one, under 2% share two, and under 1% share three or more (Figure 2).

![Figure 2: DeepFashion same-category attribute-overlap distribution, showing most pairs share 0 or 1 attribute, not 2 or more](figures/02_attribute_overlap.png)

_Figure 2. Real same-category attribute-overlap distribution, averaged equally across the 21 qualifying categories (train split). Gray = tiers B/C (0-1 shared, the bulk of real pairs); blue = tier A (2+ shared, the miner's "high overlap" definition)._

Tier A is defined as "two or more" rather than an exact count for this reason; finer-grained tiers beyond that would not be statistically well-supported by the data. We flag this here because it becomes relevant again in Technical Depth: this sparsity is a candidate explanation for why fine-tuning's effect on the attribute-aware metric specifically did not go the way we expected.

**Compatibility engine.** Trained to tell real outfits apart from fake ones. Every outfit gets a single compatibility score (the mean pairwise cosine similarity across its items' embeddings); each training step compares a real outfit's score against a fake version of it, built by swapping one item out for an item from a different outfit in the same batch, and a margin ranking loss pushes the real outfit's score above the fake one's by at least some margin.

**Hyperparameter search.** For the similarity engine, a small-scale pilot run had initially pointed to a learning rate of 1e-4 as the best setting. A full-scale sweep across all 46 real categories overturned that: 1e-5 turned out to be the only learning rate that helped across every freeze depth we tried, while 1e-4 hurt performance on average. A follow-up sweep over margin and step count then found that a margin of 0.7 over 100 steps beat the first sweep's winner by a real margin, roughly 43% relative improvement. Further rounds swept batch composition itself: weighting batches by category size made things worse (unweighted won in 9 of 9 comparisons), the category threshold discussed above was decided here too, and images-per-category/categories-per-batch were tuned last, landing on 4 images per category, 6 categories per batch. For the compatibility engine, a similarly staged search (learning rate and freeze depth, then margin, then step count) landed on the same freeze depth, block 10, and the same learning rate, 1e-5, as the similarity engine, despite being searched completely independently on a different dataset. Two further follow-up iterations refined margin and step count together, with the second iteration's gain over the first (+0.007 AUC) much smaller than the first's gain over the original sweep (+0.053), which is why we stopped searching there.

The sweeps themselves drew from the full real dataset for every config, but each config only trained for a small, fixed number of steps, cheap enough to compare dozens of configs. For the final production run, we recalculated the step count separately for each engine to guarantee full dataset coverage, since the sweeps' own step counts were only ever meant for cheap comparison between configs, not real training: similarity's margin/step-count sweep used 100 steps, each touching 4 categories at 4 images apiece (categories_per_batch was only tuned up to 6, its final value, in a later round); compatibility's sweep used 4,000 steps. Our final production configurations: similarity uses learning rate 1e-5, freeze depth 10, margin 0.7, category threshold 1,000, 4 images per category, 6 categories per batch, category-size weighting off, trained for 39,105 steps (not the sweep's 100), one full pass through the largest category, Dress. Compatibility uses learning rate 1e-5, freeze depth 10, margin 0.1, 8 outfits per batch, trained for 33,320 steps (not the sweep's 4,000), five full epochs over the training outfits, since compatibility sampling has no per-category skew to chase the way similarity's does.

## 4. Evaluation Strategy

We ran hyperparameter search in stages for both engines, iterating only against validation data and holding the official test sets back for a single evaluation each, at the very end, following both the engagement's own evaluation discipline and Lones' (2024) guidance on avoiding sequential test-set overfitting.

The similarity engine is evaluated via retrieval accuracy (does the nearest other embedding share the query's category) and an attribute-aware variant of the same metric, compared against a zero-shot baseline: the same Marqo-FashionCLIP backbone, completely untrained, with no projection head at all. The compatibility engine is evaluated via fill-in-the-blank (FITB) accuracy and compatibility AUC on Polyvore's official pre-built evaluation files, matching Vasileva et al.'s protocol exactly, compared against that same zero-shot baseline and against Vasileva et al.'s own published results on this identical benchmark, both the paper's best model and their separately released pretrained checkpoint.

A successful outcome, going in, meant beating the zero-shot baseline on both engines, and matching or beating Vasileva et al.'s published numbers specifically for compatibility.

## 5. Technical Depth

**Similarity.** We expected fine-tuning to improve accuracy meaningfully on both metrics. What we found was a genuinely mixed result.

| metric                   | Marqo-FashionCLIP, zero-shot (untrained) | Our fine-tuned model |
| ------------------------ | ---------------------------------------- | -------------------- |
| Retrieval accuracy       | 64.6%                                    | 66.4%                |
| Attribute-aware accuracy | 38.3%                                    | 22.1%                |
| Random baseline          | ~11%                                     | ~11%                 |

Retrieval accuracy only improved a small amount over the untrained backbone. Attribute-aware accuracy actually got worse after fine-tuning, 22.1% versus the untrained baseline's 38.3%. Our working explanation: fine-tuning likely pulled every image in a category very close together in embedding space, since the training signal is built around category membership first. That tight clustering helps retrieval accuracy, which only needs the nearest neighbor to share a category, almost anything in the same tight cluster will do. But it may come at a cost: once everything in a category sits nearly on top of each other, there is less room left in the embedding space to preserve the finer, attribute-level differences between items, which is exactly what the attribute-aware metric is trying to measure. The sparse attribute overlap noted in Methodology (Figure 2) plausibly compounds this: with under 3% of same-category pairs sharing two or more attributes, there is a thin, limited signal for the attribute-aware objective to learn from in the first place, which may have made it easier for the category-clustering effect to dominate.

![Figure 3: Similarity benchmark, zero-shot baseline vs. our fine-tuned model on retrieval accuracy and attribute-aware accuracy](figures/similarity_benchmark.png)

_Figure 3. Real official test-set results, similarity engine. Fine-tuning added a small gain on retrieval accuracy but regressed on attribute-aware accuracy, a genuinely mixed result, not a clean win. Compare against Figure 6, which tells the opposite story for the compatibility engine._

![Figure 4: Sample similarity model top 7 retrieved matches](figures/04_screenshot_similarity.png)

_Figure 4. A query garment image alongside its top 7 retrieved matches from the catalog, each labeled with its similarity score._

**Compatibility.** Here the picture is much more positive, and closer to what we originally expected.

| metric            | Marqo-FashionCLIP, zero-shot | Vasileva et al., paper | Vasileva et al., released checkpoint | Our fine-tuned model |
| ----------------- | ---------------------------- | ---------------------- | ------------------------------------ | -------------------- |
| FITB accuracy     | 55.1%                        | 55.3%                  | 57.6%                                | 68.6%                |
| Compatibility AUC | 0.789                        | 0.86                   | 0.88                                 | 0.938                |

Fine-tuning clearly taught the model something it did not already have, and our numbers beat both of Vasileva et al.'s. We think the gain over the zero-shot baseline makes structural sense: CLIP-style pretraining is trained to recognize when two images show the same or closely related thing, which already overlaps heavily with what similarity retrieval needs. Deciding whether a shirt and a pair of shoes complete an outfit has no comparable signal in that original pretraining objective, so there was real room for fine-tuning to add value, and the numbers back that up.

![Figure 5: Sample compatibility model top 7 retrieved matches](figures/05_screenshot_compatibility.png)

_Figure 5. An example outfit (two garments already selected - with similarity model used to infer category of selected garments) alongside the top suggested items to complete it, each labeled with its compatibility score._

That independence question came up again once both engines were built, this time as a direct experiment rather than a comparison against someone else's architecture. We built a variant of the compatibility engine that reuses the similarity engine's frozen, already-trained embeddings, adding only a small new head on top, instead of fine-tuning its own copy of the backbone. We expected some gap in favor of independent training, but assumed reuse would at least land somewhere between the untrained baseline and the fully independent model. On the validation split, the independently-trained compatibility engine scored 67.3% FITB and 0.937 AUC; the chained version scored only 31.7% and 0.636, actually below our own zero-shot baseline of 55.1% and 0.789. Reusing the similarity embedding was not neutral, it was worse than doing nothing at all. We read this as the same clustering effect from the similarity results above, showing up from the other direction: a representation optimized to pull same-category items tightly together is a poor starting point for a task that needs to recognize when different categories belong together. We ran this as a single exploratory configuration rather than a tuned sweep, due to time constraints (same batch size and margin as the independent model's winning config, a higher learning rate since this head trains from scratch rather than continuing to fine-tune an already-pretrained network), so it is possible that further tuning narrows the gap somewhat. Given that the chained model already falls below the untrained baseline, we do not think tuning would have closed the gap entirely.

![Figure 6: Compatibility benchmark, zero-shot baseline, Vasileva et al.'s paper and released-checkpoint numbers, and our fine-tuned model, on FITB accuracy and compatibility AUC](figures/compatibility_benchmark.png)

_Figure 6. Real official test-set results, compatibility engine. Gray = untrained baseline; gold = Vasileva et al.'s real published numbers (paper and released checkpoint, verified against their repo); blue = ours. The chained variant isn't shown here since it was only measured on the validation split, not test; see the comparison above instead. See Translation for the honest backbone-strength caveat on the Vasileva comparison._

![Figure 7: AFRIFASHION1600 generalization check](figures/07_screenshot_afrifashion.png)

_Figure 7. AFRIFASHION1600 generalization check._

The AFRIFASHION1600 dataset was downloaded, with a one-time holdout split taken and demo catalogs precomputed for the stretch tab, but we never built an evaluation pipeline for it, and did not train or formally evaluate either engine on this dataset. The only real check we ran was an informal eye test through the demo app, not a measured comparison against our main benchmarks. That eye test suggests the similarity engine generalized to African garments considerably better than the compatibility engine did. Compatibility handled some categories well, Gele pairings & Dress pairings in particular looked genuinely strong, but the model often struggled to distinguish male from female African attire, producing mismatched suggestions in many cases. Part of this may come from a deliberate design choice: compatible suggestions are drawn from the much larger main Polyvore catalog rather than the 1,600-image African-only one. Either way, the compatibility model itself was never trained on a single African garment, so neither catalog choice is actually validated over the other.

## 6. Translation

Put together, these results tell a clear story in some cases and mixed signals in others: the compatibility engine is where fine-tuning earned its keep, a clear win on every measure we tried, while the similarity engine's result stayed genuinely mixed, a modest gain on one metric and a real regression on another. That split itself is a useful finding for anyone deciding where to spend fine-tuning effort on a similar project. We have not fully confirmed the clustering mechanism behind the similarity regression (see Limitations below), but we think this is a real and useful finding: on this task, the pretrained model was already most of the way there, and our fine-tuning traded one kind of accuracy for another instead of improving on both.

We think independent training is the better choice here, not just an untested assumption anymore: chaining did not just underperform, it scored below the untrained baseline, a large enough gap that the structural reason described in Technical Depth feels like a reasonable explanation. We cannot say this conclusively, though. This was a single exploratory run, not a tuned comparison, and there may be confounding factors we have not identified. For our specific case, the evidence pointed toward independent training, but we would want this replicated, ideally on a different pair of tasks, before treating it as a general rule about similarity and compatibility embeddings rather than a project-specific finding.

On the win over Vasileva et al. specifically, we don't necessarily think this is apples to apples. Vasileva et al. use a more sophisticated, jointly-trained, type-conditioned architecture on a 2018-era CNN backbone, while we use a much simpler architecture on a considerably more powerful, modern pretrained backbone. A meaningful part of our advantage is plausibly backbone strength rather than a better modeling idea on our part, though we cannot conclusively separate the two: it is just as possible our simpler approach is also genuinely effective, we do not have a controlled comparison that isolates backbone strength from architecture choice. The honest framing is that a stronger pretrained backbone plus simple fine-tuning beats a weaker-backbone specialized architecture here, without a confident answer either way on how much credit belongs to the backbone versus our own approach.

For the African-garment stretch goal, the compatibility model itself was never trained on a single African garment, so the gender-mismatch issue observed in the eye test cannot be pinned on catalog choice alone. Testing African-to-African compatibility directly, instead of African-to-Western, would have been worth trying had time permitted.

**Limitations.** The attribute-aware accuracy regression is real, and we have not fully confirmed its mechanism. We would want to break retrieval accuracy down by attribute-overlap tier to test our clustering hypothesis directly, and did not have schedule left to do that rigorously. Our FITB and AUC metrics measure how well we predict what real Polyvore users paired together, not an independent expert's judgment of good style, so a high score means "predicts real pairing behavior well," not "has good taste" in any absolute sense. Our comparison against Vasileva et al. is confounded by backbone strength, as discussed above. The chaining experiment was a single, lightly-tuned configuration, not a sweep. Our demo app can only be run locally given both datasets' no-redistribution licensing, not deployed as a shareable link.

**Future work.** The clearest next step is the attribute overlap tier breakdown just mentioned, to actually explain the clustering effect rather than only name it as a hypothesis. Given how sparse real attribute overlap already is (Figure 2), this would likely also need a more richly attribute-labeled dataset than DeepFashion's to reach a statistically confident answer, not just more analysis time on the data we already have. We also considered weighting different attribute types (texture, fabric, silhouette, and so on) differently during triplet mining, but the type labels themselves looked inconsistent on inspection, so we deferred that. A calibrated, user-facing confidence threshold for the demo, so a low-confidence match is flagged as such rather than presented the same as a strong one, would be a natural usability improvement beyond this project's scope. For the African stretch goal specifically, testing compatibility search against the African-only catalog directly, instead of the main Western one, would help isolate whether the gender-mismatch issue observed in the eye test comes from that catalog choice or from the compatibility model's lack of any African training data more broadly. Actually fine-tuning the compatibility engine on African attire, rather than only embedding it with a model that never trained on it at all, would be a more direct way to make the model genuinely representative.

## 7. Broader Impacts

Both of our core datasets are heavily Western in their source imagery, which is the direct motivation for our African-garment stretch goal. A tool trained this way risks working noticeably worse, or not at all, for styles and users it was never shown during training, and we think that gap is worth measuring rather than assuming away. There is also a more general risk in how a tool like this gets used: if someone reads its output as an authoritative styling judgment rather than one input among several, the limitations we describe in Translation stop mattering in practice. The same similarity-matching technique that finds visually similar garments could, with no architectural changes, be repurposed for counterfeit detection or counterfeit matching, a use case well outside this project's own non-commercial scope but worth naming rather than ignoring. Finally, Polyvore itself shut down in 2018, and DeepFashion's images include real consumer and street photography, which is worth acknowledging even though both datasets are released for exactly this kind of academic research use.

## References

Kim, E., & Li, E. (2019, June 14). Introducing Complete the Look: A scene-based complementary recommendation system. _Pinterest Engineering_. https://medium.com/pinterest-engineering/introducing-complete-the-look-a-scene-based-complementary-recommendation-system-eb891c3fe88

Liu, Z., Luo, P., Qiu, S., Wang, X., & Tang, X. (2016). DeepFashion: Powering robust clothes recognition and retrieval with rich annotations. In _Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)_. https://openaccess.thecvf.com/content_cvpr_2016/papers/Liu_DeepFashion_Powering_Robust_CVPR_2016_paper.pdf

Lones, M. A. (2024). How to avoid machine learning pitfalls: A guide for academic researchers. _Patterns_, 5(4). https://doi.org/10.1016/j.patter.2024.101046

Oyewusi, W. F., Adekanmbi, O., Ibejih, S., Osakuade, O., Okoh, I., & Salami, M. I. (2021). AFRIFASHION1600: A contemporary African fashion dataset for computer vision. In _Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)_. https://doi.org/10.1109/CVPRW53098.2021.00446

Vasileva, M. I., Plummer, B. A., Dusad, K., Rajpal, S., Kumar, R., & Forsyth, D. (2018). Learning type-aware embeddings for fashion compatibility. In _Proceedings of the European Conference on Computer Vision (ECCV)_. https://arxiv.org/pdf/1803.09196

## Statement of Work

**Ayansola**: model architecture and training for both engines, full hyperparameter search for both engines, final production training and official evaluation, zero-shot baseline comparison, the independent-versus-chained compatibility experiment, the Gradio demo app, AFRIFASHION integration.

**Yuzuru**: dataset access and pipeline construction for both engines, FITB and compatibility-AUC evaluation harness, benchmark evaluation analysis.

**Both**: report writing and figures.

## Incorporating Feedback

This report incorporates direct feedback from our project mentor. The Project Statement explicitly covers what problem we solve, who the target user is, how they'd use it, and what changes for them once it exists, per mentor guidance that these four things not be left implicit. Results are framed throughout as expected outcome versus actual outcome rather than numbers alone. The independent-versus-chained backbone experiment was run specifically because the mentor flagged that tradeoff as an open question the report could not leave unresolved.

## Appendix A: AI-usage disclosure

Code for this project was co-authored by Ayansola and Claude (Anthropic), an AI coding assistant. Ayansola made all architecture and design decisions, directed the approach at each step, and reviewed the resulting code and results before anything was merged or treated as a real finding; Claude wrote the resulting implementation under that direction.

**Model and setup.** Claude Sonnet 5, used interactively across the project's model-building and demo-development phases.

**Workflow.** Human states a goal or decision, Claude proposes an implementation, human reviews and either approves or sends it back with specific corrections, real code runs on university HPC (Great Lakes) or locally, never simulated or assumed, and human and Claude jointly verify the output is real (job logs, exact counts, not just a completion status) before treating any number as a finding.

```mermaid
flowchart LR
    %% Define Node Styles
    classDef startEnd fill:#1e293b,stroke:#0f172a,color:#ffffff,stroke-width:2px;
    classDef process fill:#f8fafc,stroke:#64748b,color:#0f172a,stroke-width:1.5px;
    classDef decision fill:#fef3c7,stroke:#d97706,color:#92400e,stroke-width:2px;
    classDef loop fill:#e0e7ff,stroke:#4f46e5,color:#3730a3,stroke-width:1.5px;

    %% Workflow Steps
    Start([Start: Research & Plan]):::startEnd --> Plan[1. Define Goal]:::process
    Plan --> Execute[2. Claude Drafts Implementation]:::process

    %% Iterative Feedback Loop
    subgraph Iteration_Loop [Iterative Refinement Cycle]
        direction LR
        Execute --> Test[3. Testing & Evaluation]:::loop
        Test --> Review{Meets Criteria?}:::decision
        Review -- "No (Revise)" --> Refine[4. Refine & Iterate]:::loop
        Refine --> Execute
    end

    %% Finalization
    Review -- "Yes (Approved)" --> Polish[5. Final Polish & Merge]:::process
    Polish --> Final([Final Result]):::startEnd
```

**How prompts were composed.** Most prompts were short, direct reactions to something already in front of me, code or logs, rather than open-ended requests written from scratch, often phrased as a question challenging a specific claim or number, not an instruction. **Paraphrased example**: "Looking at the sampler logic reviewed, there seems to be a gap, a batch can still end up pulling from just one category. That's not actually useful for mining. Let's make sure every batch spans multiple categories." This caught a real bug in the category-balanced batch sampler.

**How outputs were evaluated.** Two main mechanisms: code review (reading an implementation directly, reasoning through its logic before trusting it) and manual verification of real outputs (checking actual numbers in logs and results against independently known expectations, not trusting a "completed" or "success" status alone). **Example**: noticing a training run finish in a suspiciously short 59 seconds, I checked the sampler's code myself and calculated that each "epoch" only touched about 176 of the real 209,222 training images, not a full pass through the dataset as the term implies. Flagging this directly to Claude led to the methodology fix already described in Methodology: recalculating the final production step count for genuine full-dataset coverage.

## Appendix B: Demo app screenshots and demo video

**Demo video**: [YouTube (unlisted)](https://youtu.be/8KN-d1UJHs4)

**Trained models and catalogs**: [`models-v1` release](https://github.com/sole1907/stylematch-mads-capstone/releases/tag/models-v1)

![alt text](figures/08_similarity_appendix.png)
_Figure 8: A floral maxi dress query returns seven other maxi dresses, all scoring 0.999._
![alt text](figures/09_similarity_appendix.png)
_Figure 9: A pair of jeans returns seven other jeans, different washes and cuts._
![alt text](figures/10_similarity_appendix.png)
_Figure 10: A mini skirt returns seven other skirts, scores 0.984–0.996._

![alt text](figures/11_compatibility_appendix.png)
_Figure 11: Jeans correctly inferred as "bottoms," returning compatible sweaters, a jacket, and boots._
![alt text](figures/12_compatibility_appendix.png)
_Figure 12: A shirt correctly inferred as "tops," returning compatible denim jackets, sunglasses, and a hat._
![alt text](figures/13_compatibility_appendix.png)
_Figure 13: A red sweater and wide-leg jeans, both inferred correctly, return color-coordinated burgundy shoes and bags._

![alt text](figures/14_afrifashion_appendix.png)
_Figure 14: A red dress, inferred as Wrapper and Blouse (Polyvore: all-body), returns similar African dresses and well color-coordinated burgundy shoes and bags, one of the stronger examples, alongside Gele in Technical Depth._
![alt text](figures/15_afrifashion_appendix.png)
_Figure 15: A green African-print shirt, inferred as African_Shirts (Polyvore: tops), returns similar African-print tops, but the compatible accessories score noticeably lower and pair less convincingly._
![alt text](figures/16_afrifashion_appendix.png)
_Figure 16: A two-piece African outfit, inferred as Buba and Trouser (Polyvore: all-body), returns similar African outfits, but like African_Shirts, the compatible jewelry doesn't pair as convincingly as Gele or the dress example did._
