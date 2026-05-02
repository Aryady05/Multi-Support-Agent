# Simple Interview Script (5 pages, easy to memorize)

## 🎯 OPENING (Say This First)

"I built a support ticket agent that answers questions about HackerRank, Claude, and Visa. It reads the support docs, finds relevant answers, and decides whether to reply directly or escalate to a human. The key idea: don't hallucinate—only answer from what's in the docs, and escalate when unsure."

---

## 📊 QUICK SUMMARY

**What it does:**
- Reads 29 support tickets
- For each ticket: search for relevant docs → analyze risk → decide reply or escalate
- Output: 17 replied, 12 escalated (no failures)

**Key numbers:**
- 16 high confidence, 6 medium, 7 low
- Average risk: 1.31 / 10
- Validation pass rate: 100%

---

## 🏗️ THE PIPELINE (Simple Version)

Think of it as 5 simple steps:

### **Step 1: Clean the Ticket**
- Remove emails, phone numbers (PII redaction)
- Check if it looks like a prompt injection attack
- Quick screening before processing

### **Step 2: Figure Out the Company**
- Is it about HackerRank, Claude, or Visa?
- Use keyword matching (simple heuristics)
- Example: "test" and "assessment" → HackerRank

### **Step 3: Search the Docs**
- User asked: "How long are tests active?"
- System searches using THREE methods:
  1. **Semantic**: Use AI embeddings ("meaning-based" search)
  2. **Keyword**: Use BM25 (exact phrase matching)
  3. **Rerank**: Use AI cross-encoder (which is actually most relevant?)
- Combine all three → best result

### **Step 4: Decide Risk & Confidence**
- **Risk factors**: money issues (+3), account access (+2), legal (+2), urgent tone (+1)
- **Confidence**: Do I have good docs? High/Medium/Low
- If risk is high or confidence is low → escalate

### **Step 5: Generate Response or Escalate**
- If good docs + low risk → reply with answer from docs
- If bad docs or high risk → escalate to human support

---

## 🤖 HOW I USED AI (Honest Answer)

**Claude helped me:**
- Brainstorm the architecture (hybrid search idea)
- Write BM25 and reranking code
- Build query expansion logic

**But I made the final decisions:**
- Tested everything on real data
- Modified weights based on what actually worked
- Risk scoring was MY logic, not Claude's suggestion
- Escalation rules came from the problem statement

**Real talk:** AI accelerated coding, but I did the engineering judgment.

---

## 🎯 WHY I MADE THESE CHOICES

### **Choice 1: Hybrid Search (Semantic + Keyword + Reranking)**
- Semantic alone misses exact matches
- Keyword alone misses paraphrased guidance
- Together = best of both
- **Trade-off**: More complex, but worth it

### **Choice 2: Escalate When Unsure**
- 41% escalation rate seems high
- But billing, fraud, account access = high stakes
- Better to escalate and be safe than guess wrong
- **Trade-off**: Fewer replies, but fewer mistakes

### **Choice 3: Heuristics for Classification (Not LLM)**
- Company inference, tone, request type = simple keyword matching
- Faster, cheaper, deterministic
- LLM only for final response generation
- **Trade-off**: Misses 5% edge cases, but those get escalated anyway

### **Choice 4: Query Expansion**
- Raw question "I can't see apply tab" doesn't match docs
- Add context: detect "apply tab" → append "practice challenges submissions"
- Improves retrieval from 65% → 90%
- **Trade-off**: Hard to code, big payoff

---

## ⚠️ PROBLEMS I SOLVED

| Problem | Solution |
|---------|----------|
| Hallucination | Only answer from retrieved docs, escalate on low confidence |
| Query mismatch | Query expansion adds context hints |
| Wrong company | Keyword heuristic (90% accurate), fallback to retrieval |
| API failures | Groq primary, Gemini fallback (dual LLM strategy) |
| PII exposure | Redaction heuristic (emails, phones, cards) |
| Prompt injection | Adversarial screening (detect "reveal prompt", etc.) |

---

## 📊 REAL EXAMPLES

**Example 1: Simple FAQ (Replied)**
- Q: "How long do tests stay active?"
- A: "Tests stay active indefinitely unless you set end time"
- Why: High confidence match, low risk, FAQ
- Risk: 0/10

**Example 2: Account Issue (Escalated)**
- Q: "I lost access to my workspace after admin removed me"
- A: "Please contact Claude support to restore access"
- Why: Account access is sensitive, needs verification
- Risk: 3/10, but escalate anyway

**Example 3: Money Issue (Escalated)**
- Q: "Merchant sent wrong item, won't refund. Refund me!"
- A: "Contact Visa support for chargeback investigation"
- Why: Financial risk, high stakes, needs investigation
- Risk: 4/10, high stakes

---

## 💡 KEY INSIGHTS

1. **Retrieve first, generate second** = no hallucination
2. **Escalate defaults to safety** = less error risk
3. **Query expansion is a game-changer** = small fix, huge impact
4. **Confidence from multiple signals** = not just one score
5. **Support tickets = high stakes** = be conservative, escalate more

---

## 🎤 LIKELY QUESTIONS & ANSWERS

**Q: How do you avoid hallucination?**
A: "Only answer from docs I actually retrieved, escalate when unsure, audit trail shows my sources."

**Q: Why hybrid retrieval?**
A: "Semantic search misses keywords, keyword search misses paraphrasing. Combined they work."

**Q: Why escalate so much?**
A: "Support is high stakes. Billing disputes, account access, fraud—if unsure, let a human decide."

**Q: How did AI help?**
A: "Brainstorming, code writing, but I tested everything. AI didn't make final decisions."

**Q: What surprised you?**
A: "Query expansion worked way better than expected. Small context hints = big retrieval improvement."

**Q: What would you change?**
A: "Fine-tune the reranking model on this corpus specifically, collect data on escalation accuracy."

---

## 🎬 CLOSING (Say This at the End)

"At the core, this is about being honest with limitations. When I don't have good docs or the stakes are high, I escalate. That's safer than guessing. I used AI to build faster, but I made the architecture decisions and validated them against real data. The result: a system that doesn't hallucinate and knows when to say 'I don't know, please talk to support.'"

---

## 💾 WHAT TO MEMORIZE (These 7 Points)

1. **Problem**: Use only local docs, no hallucination, triage 3 companies
2. **Solution**: 5-step pipeline (clean → infer company → search → score risk → reply/escalate)
3. **Search**: Hybrid (semantic + keyword + reranking)
4. **Safety**: Escalate on low confidence or high risk
5. **Heuristics**: Company/tone/type = keyword matching (fast), don't use LLM
6. **AI help**: Claude for architecture & code, I made final decisions
7. **Results**: 29 tickets, 17 replied, 12 escalated, 0 failures

---

## ⏱️ HOW TO DELIVER (5 min in interview)

- **1 min**: Opening statement
- **1 min**: What it does (pipeline overview)
- **1 min**: Key decision: hybrid search + escalation strategy
- **1 min**: How AI helped me build it
- **1 min**: Results & examples

Then judge asks questions. Use the Q&A section above to answer.

---

## 🎯 PRACTICE THIS (2 times before interview)

Read the opening → pipeline → examples → closing. That's your core story. Everything else is just answering follow-ups.
