"""Prompt-compatible deterministic ticket triage fallback."""
LABELS=('refund','wrong_item','payment_failure','food_quality','account','delivery_delay')
RULES={
 'payment_failure':['payment','upi','debited','charged','transaction','bank','paid but','deducted'],
 'wrong_item':['different dish','wrong item','wrong dish','received a different','missing item','missing dish'],
 'food_quality':['spoiled','smelled','smell','tasted','quality','stale','cold food','rotten'],
 'account':['account','profile','mobile number','phone number','delete','password','login'],
 'delivery_delay':['rider','delivery','late','delayed','arrived','tracking','not picking','partner'],
 'refund':['refund','reimbursement','money back','cancelled','cancellation','compensation']}
def classify_ticket(text: str, prompt: str='zero_shot') -> dict:
    t=str(text).lower(); scores={k:sum(w in t for w in terms) for k,terms in RULES.items()}
    # Explicit priority: payment failure, wrong item, food quality, account, delivery, refund.
    priority=['payment_failure','wrong_item','food_quality','account','delivery_delay','refund']
    best=max(scores.values())
    pred=next((k for k in priority if scores[k]==best), 'delivery_delay')
    return {'category':pred}
