# SpamShield

SpamShield is a local lab for comparing message classifiers. It separates English SMS spam, English email spam and toxicity in English, Spanish and German. Each task has its own training data, models and review policy.

**How far does a strong spam filter travel?** DistilBERT scored 0.9997 average precision on held-out Enron-Spam. On independent SpamAssassin mail it scored 0.8298. A logistic regression using word features scored **0.9155** on the same external messages.

## Explore the results

With Node.js 24 or 26, npm and GNU Make, run these commands from the repository root.

```sh
make ui-setup
make ui
```

Open [Analytics](http://127.0.0.1:5173/#analytics). The browser verifies the published aggregates and displays them without Python, a GPU or model weights. Try moving the **Dev** threshold, then switch to **Test** to see the frozen results. Compare precision, missed messages, calibration, response time and memory on the same slice.

<details>
<summary>View the analytics screen with the SMS development split</summary>

![Development metrics, threshold explorer, reliability plot, model comparison and active learning curves](images/analytics.png)

</details>

## Try a message

For live inference, prepare a [local model store](RUN.md#full-reproduction) first. Leave `make ui` running and start `make api-cuda` in another terminal with the same store. Use `make api` for CPU models. Open [Analyze](http://127.0.0.1:5173/) and choose **Synthetic example**.

![A synthetic prize message receives a 97.6 percent spam score and a Flag decision from the tuned linear SVC](images/message.png)

The **label** uses a 50% cutoff. The **decision** applies the model's review and flag thresholds. Inspect word contributions, compare models or try a CSV in **Batch review**. Review actions stay in the session by default and never retrain a model. SpamShield reads no inboxes and sends no messages.

## Held-out results

Each row shows the same model on the primary test split and on a separately collected corpus. Brackets give 95% intervals from 1,000 whole-group bootstrap samples.

| Task and model | Metric | Primary test | External |
| --- | --- | --- | --- |
| [SMS](results/sms/results.json) · RoBERTa | AP | UCI · 0.9919 [0.9818, 0.9982] | India · 0.9983 [0.9965, 0.9996] |
| [Email](results/email/results.json) · DistilBERT | AP | Enron-Spam · 0.9997 [0.9995, 0.9998] | SpamAssassin · 0.8298 [0.8044, 0.8549] |
| [Toxicity](results/toxicity/results.json) · pooled XLM-R | Macro F1 | TextDetox · 0.9083 [0.8971, 0.9178] | ToxicChat · 0.6406 [0.6170, 0.6638] |

AP means average precision. Toxicity uses two-class macro F1 at 0.5, averaged equally over three languages on TextDetox. ToxicChat covers English only. Annotation rules, topics and class frequencies differ across collections.

- On SMS, the combined word and character SVC reached 0.9887 AP. Distillation changed the supervised student's AP by −0.0029, with a paired interval of −0.0072 to +0.0006. There was no clear gain.
- Both SMS INT8 variants are experimental. The supervised export shifted a test probability by 0.2114, above the 0.20 limit.
- The tuned email SVC flagged SpamAssassin messages with just 45.5% precision. The 98% development target gives no production guarantee.
- The tuned linear model beat XLM-R by 0.0030 macro F1 on German. A small synthetic probe of identity mentions cannot establish fairness.

## Check the evidence

```sh
make setup
make reproduce
```

The CPU checks validate the [public reports](results/results.json) and the [local replay record](results/reproduction.json). A clean training run on an RTX 4060 Laptop reproduced all 181 decision digests and 29,082 numerical comparisons exactly on this machine. GitHub Actions checks the saved evidence on CPU.

See [RUN.md](RUN.md) for the full CUDA pipeline, recovery, Docker, monitoring and [data attribution](results/sources.json).
