Significance: paired student test, p < 0.05 (superscript letters = significantly better than that run)

```
#    Model             NDCG@10      Recall@100    MRR@10
---  ----------------  -----------  ------------  -----------
a    bm25              0.259        0.549         0.316
b    minilm            0.388ᵃ       0.720ᵃ        0.453ᵃ
c    hybrid-minilm     0.369ᵃ       0.713ᵃ        0.443ᵃ
d    minilm-ft         0.415ᵃᵇᶜᵉ    0.735ᵃᶜ       0.484ᵃᵇᶜ
e    hybrid-minilm-ft  0.387ᵃᶜ      0.721ᵃ        0.458ᵃᶜ
f    gemma             0.496ᵃᵇᶜᵈᵉᵍ  0.812ᵃᵇᶜᵈᵉᵍ   0.569ᵃᵇᶜᵈᵉᵍ
g    hybrid-gemma      0.390ᵃᶜ      0.776ᵃᵇᶜᵈᵉ    0.470ᵃᶜ
```
