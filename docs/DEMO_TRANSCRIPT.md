# End-to-End Local Demo Transcript

Recorded live on **2026-12-29 15:08 UTC** — zero external paid APIs at inference.

## Runtime Configuration
- **Hardware:** Intel Core i7-7500U (2 cores / 4 threads), 3.87 GB RAM, CPU-only
- **Corpus:** 10 real public `.gov.sa` documents (1266 frozen chunks from `corpus/raw/index_e5_small.json`)
- **Embedder:** `intfloat/multilingual-e5-small` (`dim=384`, L2 unit-normalized, `query:` / `passage:` prefixes)
- **Local LLM:** `llama.cpp:qwen2.5-0.5b-instruct-q4_k_m.gguf` (`Qwen/Qwen2.5-0.5B-Instruct-GGUF`, license `Apache-2.0`, `491.4 MB` Q4_K_M)
- **Orchestration:** LangGraph `StateGraph` with `SqliteSaver` persistent session memory + single HITL review flag

---

## 1. MSA Arabic
- **Session ID:** `demo-msa`
- **Question:** ما هي حقوق صاحب البيانات الشخصية وفق النظام؟
- **Outcome:** `GROUNDED ANSWER` | **HITL Flag:** `False`
- **Latency:** `36562.5 ms` total (LLM generation: `11132.7 ms`, `668` prompt / `114` completion tokens)
- **LangGraph Route:** `guardrail_input -> contextualize -> retrieve -> evidence_gate -> generate -> verify_citations -> finalize`

**Top Retrieved Chunks:**
- `pdpl-ir-ar::p5::c2` (`doc=pdpl-ir-ar`, `p.5`, `dense=0.8732`, `bm25=17.20`): 1- دون الإخلال بأحكام المادة )التاسعة( والمادة )السادسة عشرة( من النظام، يكون لصاحب البيانات الشخصية حق الوصول إلى بياناته الشخصية المتوافرة لدى جهة التحكم مع مراعاة ما يلي: أ- لى ...
- `pdpl-ar::p1::c8` (`doc=pdpl-ar`, `p.1`, `dense=0.8785`, `bm25=0.00`): صاحب البيانات الشخصية: الفرد الذي تتعلق به البيانات الشخصية أو من يمثله أو من له الولاية الشرعية عليه.  الجهة العامة: أي وزارة أو مصلحة أو مؤسسة عامة أو هيئة عامة، أو أي جهة عامة م...
- `pdpl-ir-ar::p5::c4` (`doc=pdpl-ir-ar`, `p.5`, `dense=0.8664`, `bm25=15.54`): يكون لصاحب البيانات الشخصية الحق في طلب الحصول على نسخة من بياناته الشخصية بصيغة مقروءة وواضحة، مع مراعاة ما يلي: 1- ألا تؤثر ممارسة الحق في الحصول على البيانات الشخصية سلباً على ح...

**Local LLM Response:**
> حقوق صاحب البيانات الشخصية تشمل حق الوصول إلى بياناته الشخصية المتوافرة لدى جهة التحكم، مع مراعاة ما يلي: أ- لى البيانات الشخصية سلباً على حقوق الغير، مثل: ألا تؤثر ممارسة الحق في الوصول إ حقوق الملكية الفكرية أو الأسرار التجارية. ! ب- أو الشخصية، البيانات صاحب يقدمها طلب على بناءً الشخصية البيانات إلى الوصول إتاحة وسيلة توفرها جهة التحكم لتمكين صاحب. [pdpl-ir-ar::p5::c2] [pdpl-ar::p1::c8]

**Validated Citations:**
- `[pdpl-ir-ar::p5::c2]` (`pdpl-ir-ar`, page `5`, `ar`): 1- دون الإخلال بأحكام المادة )التاسعة( والمادة )السادسة عشرة( من النظام، يكون لصاحب البيانات الشخصية حق الوصول إلى بياناته الشخصية المتوافرة لدى جهة التحكم مع م
- `[pdpl-ar::p1::c8]` (`pdpl-ar`, page `1`, `ar`): صاحب البيانات الشخصية: الفرد الذي تتعلق به البيانات الشخصية أو من يمثله أو من له الولاية الشرعية عليه.  الجهة العامة: أي وزارة أو مصلحة أو مؤسسة عامة أو هيئة عا

---

## 2. Dialect Arabic
- **Session ID:** `demo-dialect`
- **Question:** أقدر أطلب حذف بياناتي من أي شركة؟
- **Outcome:** `GROUNDED ANSWER` | **HITL Flag:** `False`
- **Latency:** `6446.3 ms` total (LLM generation: `6209.3 ms`, `728` prompt / `17` completion tokens)
- **LangGraph Route:** `guardrail_input -> contextualize -> retrieve -> evidence_gate -> generate -> verify_citations -> finalize`

**Top Retrieved Chunks:**
- `nca-ecc-ar::p21::c5` (`doc=nca-ecc-ar`, `p.21`, `dense=0.8391`, `bm25=4.22`): حذف البيانات والمعلومات )الخاصة بالجهة( المخزنة على الأجهزة المحمولة وأجهزة ) BYOD ( عند فقدان الأجهزة أو بعد انتهاء/إنهاء العلاقة الوظيفية مع الجهة.  ٢ - ٦ - ٣ - ٣  التوعية الأمني...
- `pdpl-ir-ar::p8::c1` (`doc=pdpl-ir-ar`, `p.8`, `dense=0.8424`, `bm25=0.00`): !)*! ةقفاوملا نع لودعلا: ةرشع ةيناثلا ةداملا 1- لصاحب البيانات الشخصية العدول عن موافقته على معالجة بياناته الشخصية في أي وقت، وله إبلاغ جهة التحكم بذلك بأي من الوسائل المتاحة وفقا...
- `pdpl-ir-ar::p5::c4` (`doc=pdpl-ir-ar`, `p.5`, `dense=0.8366`, `bm25=0.00`): يكون لصاحب البيانات الشخصية الحق في طلب الحصول على نسخة من بياناته الشخصية بصيغة مقروءة وواضحة، مع مراعاة ما يلي: 1- ألا تؤثر ممارسة الحق في الحصول على البيانات الشخصية سلباً على ح...

**Local LLM Response:**
> أقدر أطلب حذف بياناتي من أي شركة. [nca-ecc-ar::p21::c5]

**Validated Citations:**
- `[nca-ecc-ar::p21::c5]` (`nca-ecc-ar`, page `21`, `ar`): حذف البيانات والمعلومات )الخاصة بالجهة( المخزنة على الأجهزة المحمولة وأجهزة ) BYOD ( عند فقدان الأجهزة أو بعد انتهاء/إنهاء العلاقة الوظيفية مع الجهة.  ٢ - ٦ - ٣

---

## 3. English (PDPL Breach)
- **Session ID:** `demo-en`
- **Question:** Within how many hours must a controller notify SDAIA of a personal data breach?
- **Outcome:** `GROUNDED ANSWER` | **HITL Flag:** `False`
- **Latency:** `6845.9 ms` total (LLM generation: `6572.8 ms`, `419` prompt / `40` completion tokens)
- **LangGraph Route:** `guardrail_input -> contextualize -> retrieve -> evidence_gate -> generate -> verify_citations -> finalize`

**Top Retrieved Chunks:**
- `pdpl-ir-en::p16::c2` (`doc=pdpl-ir-en`, `p.16`, `dense=0.8827`, `bm25=22.13`): standards, and rules issued by the National Cybersecurity Authority, or adopt recognized best practices and cybersecurity standards If the Controller is not obligated to follow the...
- `pdpl-ir-en::p17::c1` (`doc=pdpl-ir-en`, `p.17`, `dense=0.8675`, `bm25=20.99`): ! ! ! ! 2- If the Controller is not able to provide any of the required information within (72) hours from the time it became aware of the Personal Data Breach in accordance with p...
- `pdpl-ir-en::p16::c3` (`doc=pdpl-ir-en`, `p.16`, `dense=0.8691`, `bm25=18.77`): a delay not exceeding (72) hours of becoming aware of the incident, if such incident potentially causes harm to the Personal Data, or to Data Subject or conflict with their rights ...

**Local LLM Response:**
> Within a delay not exceeding 72 hours of becoming aware of the Personal Data Breach, the Controller shall notify the Competent Authority. Article 24: Notification of Personal Data Breach [pdpl-ir-en::p16::c2] [pdpl-ir-en::p17::c1]

**Validated Citations:**
- `[pdpl-ir-en::p16::c2]` (`pdpl-ir-en`, page `16`, `en`): standards, and rules issued by the National Cybersecurity Authority, or adopt recognized best practices and cybersecurity standards If the Controller is not obl
- `[pdpl-ir-en::p17::c1]` (`pdpl-ir-en`, page `17`, `en`): ! ! ! ! 2- If the Controller is not able to provide any of the required information within (72) hours from the time it became aware of the Personal Data Breach 

---

## 4. English Follow-Up (Same Session Memory)
- **Session ID:** `demo-en`
- **Question:** What if the controller cannot provide all details within that time?
- **Contextualized Query (Session Memory):** Within how many hours must a controller notify SDAIA of a personal data breach? What if the controller cannot provide all details within that time?
- **Outcome:** `GROUNDED ANSWER` | **HITL Flag:** `False`
- **Latency:** `7270.1 ms` total (LLM generation: `6993.9 ms`, `508` prompt / `60` completion tokens)
- **LangGraph Route:** `guardrail_input -> contextualize -> retrieve -> evidence_gate -> generate -> verify_citations -> finalize`

**Top Retrieved Chunks:**
- `pdpl-ir-en::p17::c1` (`doc=pdpl-ir-en`, `p.17`, `dense=0.9144`, `bm25=39.98`): ! ! ! ! 2- If the Controller is not able to provide any of the required information within (72) hours from the time it became aware of the Personal Data Breach in accordance with p...
- `pdpl-ir-en::p16::c2` (`doc=pdpl-ir-en`, `p.16`, `dense=0.9087`, `bm25=31.61`): standards, and rules issued by the National Cybersecurity Authority, or adopt recognized best practices and cybersecurity standards If the Controller is not obligated to follow the...
- `pdpl-ir-en::p16::c3` (`doc=pdpl-ir-en`, `p.16`, `dense=0.9022`, `bm25=29.28`): a delay not exceeding (72) hours of becoming aware of the incident, if such incident potentially causes harm to the Personal Data, or to Data Subject or conflict with their rights ...

**Local LLM Response:**
> If the controller is unable to provide all details within the 72-hour delay, it shall provide it as soon as possible, along with justifications for the delay. Article 24: Notification of Personal Data Breach [pdpl-ir-en::p16::c2]

**Validated Citations:**
- `[pdpl-ir-en::p16::c2]` (`pdpl-ir-en`, page `16`, `en`): standards, and rules issued by the National Cybersecurity Authority, or adopt recognized best practices and cybersecurity standards If the Controller is not obl

---

## 5. Cross-Lingual (AR/EN Mixed)
- **Session ID:** `demo-xling`
- **Question:** How does the PDPL define معالجة البيانات؟
- **Outcome:** `GROUNDED ANSWER` | **HITL Flag:** `False`
- **Latency:** `8136.1 ms` total (LLM generation: `7879.2 ms`, `650` prompt / `46` completion tokens)
- **LangGraph Route:** `guardrail_input -> contextualize -> retrieve -> evidence_gate -> generate -> verify_citations -> finalize`

**Top Retrieved Chunks:**
- `pdpl-ir-ar::p11::c5` (`doc=pdpl-ir-ar`, `p.11`, `dense=0.8225`, `bm25=6.54`): عليها في الفقرات )1( و2( و 4( و 5( و6لعاشرة( من النظام، الالتزام بما يأتي: ( من المادة )ا ! أ- تحديد الغرض من المعالجة بوضوح ودقة، وتضمينه في سجلات أنشطة معالجة البيانات الشخصية.! ...
- `pdpl-ir-ar::p19::c1` (`doc=pdpl-ir-ar`, `p.19`, `dense=0.8305`, `bm25=5.66`): !+)! ةيصخشلا تانايبلا ةيامح لوؤسم: نوثلاثلاو ةيناثلا ةداملا 1- وذلك الشخصية، البيانات حماية عن مسؤولاً ليكون أكثر أو شخص تحديد أو بتعيين التحكم جهة تقوم في أي من الحالات الآتية: أ-...
- `pdpl-ir-ar::p15::c3` (`doc=pdpl-ir-ar`, `p.15`, `dense=0.8155`, `bm25=6.19`): التي تتطلب بطبيعتها مراقبة ام تقنيات ناشئة، مستمرة لأصحاب البيانات الشخصية، أو معالجة بيانات شخصية باستخد أو اتخاذ قرارات مبنية على المعالجة الآلية للبيانات الشخصية. ! د- تقديم منت...

**Local LLM Response:**
> PDPL defines معالجة البيانات as "توضيح الغرض من المعالجة بوضوح ودقة، وتضمينه في سجلات أنشطة معالجة البيانات الشخصية!" [pdpl-ir-ar::p11::c5]

**Validated Citations:**
- `[pdpl-ir-ar::p11::c5]` (`pdpl-ir-ar`, page `11`, `ar`): عليها في الفقرات )1( و2( و 4( و 5( و6لعاشرة( من النظام، الالتزام بما يأتي: ( من المادة )ا ! أ- تحديد الغرض من المعالجة بوضوح ودقة، وتضمينه في سجلات أنشطة معالجة

---

## 6. Unanswerable (Must Refuse)
- **Session ID:** `demo-unans`
- **Question:** What is SDAIA's office rent in Riyadh?
- **Outcome:** `REFUSED (insufficient_evidence)` | **HITL Flag:** `False`
- **Latency:** `306.4 ms` total
- **LangGraph Route:** `guardrail_input -> contextualize -> retrieve -> evidence_gate -> refuse`

**Top Retrieved Chunks:**
- `nca-ecc-en::p50::c3` (`doc=nca-ecc-en`, `p.50`, `dense=0.8149`, `bm25=7.02`): Deletion Sub-control 4-2-3-3 Entity’s information hosting and storage must be inside the Kingdom of Saudi Arabia. Controls related to data localization have been transferred from t...
- `nca-ecc-en::p54::c2` (`doc=nca-ecc-en`, `p.54`, `dense=0.7888`, `bm25=7.29`): individual. For the National Data Management Office (NDMO) at the Saudi Data and Artificial Intelligence Authority mandates, entities must refer to the National Data Management Off...
- `nca-ecc-en::p54::c1` (`doc=nca-ecc-en`, `p.54`, `dense=0.7831`, `bm25=5.26`): Essential Cybersecurity Controls مقيد- دودحم 51 Document classification: Public TLP: White مقيد- محدود Version Date ECC – 2 : 2024 2024 Update type Section Previous text Updated te...

**Local LLM Response:**
> Insufficient grounded evidence in the indexed corpus to answer this question reliably.

**Validated Citations:** None (refused cleanly).

---
