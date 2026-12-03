# Reference verification: Luis's sections

| Key | Cited in | Checked against | Result |
|---|---|---|---|
| `harries1999splice` | `sections/luis_streams.tex` (Elec2) | OpenML dataset 151, description field: https://www.openml.org/api/v1/json/data/151 (read 3 Dec 2026) | OpenML gives "M. Harries. Splice-2 comparative evaluation: Electricity pricing. Technical report, The University of South Wales, 1999." Title, author, type and year match the entry. OpenML writes "University of South Wales"; the entry uses The University of New South Wales, the usual reading of that line, but no second source has confirmed it yet. No report number is given in the entry because none could be confirmed. Before submission, check the institution against a library record or the reference list of Gama et al., "Learning with drift detection", SBIA 2004. |

The same OpenML record also gives the facts used in the Elec2 paragraph: 45,312 instances from 7 May 1996 to
5 December 1998, one instance per 30 minutes, and the class label as the change of the NSW price relative to a
moving average of the last 24 hours. It does not say why the Victoria features are constant early in the
series, so the paper no longer gives a reason (`luis_streams.tex`, 3 Dec).
