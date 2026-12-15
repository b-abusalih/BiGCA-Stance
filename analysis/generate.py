"""Reconstruct all rule-generated training rows from eligible source messages and verify their fields."""
import sys,random,re
from collections import Counter
import pandas as pd
from corpus import load,norm,tok

SCENARIOS='''mobile coverage|calls now stay connected|calls still cut out|which suburb has the coverage issue
home internet|the connection is stable again|the connection still drops out|which modem is in use
mobile data|the data allowance is sufficient|the data allowance is too small|how much data is included
roaming|the roaming charge is reasonable|the roaming charge is excessive|which countries are covered
number transfer|the number transfer went smoothly|the number transfer has taken too long|when the transfer is scheduled
SIM activation|the SIM activated without trouble|the SIM still will not activate|which activation method is required
account login|the login process works properly now|the login process is still unreliable|whether the login uses a password
app update|the update has made the app easier to use|the update has made the app harder to use|which app version is installed
billing correction|the corrected bill is accurate|the corrected bill still contains errors|when the revised bill is available
refund|the refund was handled promptly|the refund has taken far too long|when the refund will appear
card replacement|the replacement card arrived promptly|the replacement card arrived too late|how the replacement card will be delivered
fraud alert|the fraud alert was useful|the fraud alert was misleading|how fraud alerts are delivered
bank transfer|the transfer went through without problems|the transfer process is unnecessarily slow|what the transfer limit is
branch access|the branch hours suit local customers|the branch hours are inconvenient|which branch is open on Saturday
ATM access|the new ATM location is convenient|the new ATM location is inconvenient|where the nearest ATM is located
savings account|the account terms are fair|the account terms are unfair|how the interest is calculated
transaction fee|the fee is reasonable for the service|the fee is excessive for the service|when the fee is charged
support queue|the wait for support was reasonable|the wait for support was unacceptable|what time the support line opens
complaint handling|the complaint was dealt with properly|the complaint was dismissed without resolution|who is handling the complaint
store collection|the collection process was convenient|the collection process was disorganised|where collection orders are picked up
grocery delivery|the delivery arrived within the promised window|the delivery missed the promised window|what delivery windows are available
product return|the return process was straightforward|the return process was unnecessarily difficult|how many days are allowed for returns
product quality|the product met expectations|the product failed to meet expectations|which model is currently available
stock availability|the stock information was accurate|the stock information was misleading|when stock levels are updated
loyalty points|the points system is useful|the points system is confusing|how points are redeemed
checkout|the checkout process was quick|the checkout process was frustratingly slow|which payment methods are accepted
flight change|the flight change was handled well|the flight change was handled poorly|when the revised itinerary is issued
baggage claim|the baggage claim was resolved properly|the baggage claim is still unresolved|where the baggage claim desk is
seat selection|the seat selection process was simple|the seat selection process was unnecessarily complicated|when seat selection opens
ride booking|the booking experience was reliable|the booking experience was unreliable|which ride options are available
fare adjustment|the fare adjustment was fair|the fare adjustment was unfair|how the fare is calculated
service cancellation|the cancellation process was straightforward|the cancellation process was obstructive|when the cancellation takes effect
subscription renewal|the renewal terms were clearly explained|the renewal terms were not clearly explained|when the subscription renews
appointment booking|the booking system was convenient|the booking system was difficult to use|which appointment times are available
website accessibility|the website is easier to navigate now|the website remains difficult to navigate|where the accessibility settings are
technical repair|the repair restored the service|the repair failed to restore the service|when the technician is expected
outage notification|the outage updates were helpful|the outage updates were inadequate|where outage updates are published
installation|the installation was completed as promised|the installation was not completed as promised|when the installation is scheduled
warranty claim|the warranty claim was handled fairly|the warranty claim was handled unfairly|what the warranty covers
online order|the order arrived as described|the order did not match the description|where the order status is displayed'''
SCENARIOS=[x.split('|') for x in SCENARIOS.splitlines()]
# Each frame has an evaluative proposition or a factual topic. Same acknowledgement
# is intentionally paired with different propositions for contrastive supervision.
EVAL_FRAMES=["Just to check, would you say {p}?", "Is it fair to say {p}?", "Can you confirm that {p}?", "Am I understanding correctly that {p}?", "Is your view that {p}?", "So your experience was that {p}, is that right?", "For our feedback record, do you agree that {p}?", "Would you describe your experience by saying {p}?", "Have I got this right: {p}?", "Are you telling us that {p}?", "To clarify your feedback, is it true that {p}?", "Does this accurately summarise your feedback: {p}?"]
FACT_FRAMES=["Are you asking {q}?", "Just confirming, is your question about {q}?", "Have I understood correctly that you want to know {q}?", "Is the information you need {q}?", "To clarify, are you trying to find out {q}?", "Can I confirm that you are checking {q}?", "Is it {q} that you need to know?", "Would you like us to clarify {q}?", "Are you contacting us to check {q}?", "Is your query simply about {q}?"]
ACKS=["Yes, that's right.","Exactly, you've got it.","Yep, that's what I meant.","That's correct.","Yes, precisely.","You've understood me correctly.","That's exactly it.","Correct, thanks for checking.","Yes, that's what I was saying.","Yep, spot on.","That's it, nothing more.","Yes, that sums it up.","That's right, thanks.","Correct, that's the point.","You've got the right idea.","Yes, that is correct.","Exactly what I meant.","That's what I was trying to say.","Yes, you've got it now.","That's correct, cheers.","Yep, correct.","Yes, you have understood.","That's the one.","Exactly so.","That is what I meant."]
PREFIX=["Hi there. ","Thanks for getting back to us. ","Thanks for the clarification. ","Hello, ","Thanks for reaching out. ","", "", "", "Following up on your message: ","Thanks for the reply. "]
# Broad customer-service prompts usable with all three stances.
PROMPTS=["How did you find the {t} process?", "We're reviewing feedback on {t}. How was your experience?", "Can you let us know how things went with {t}?", "Checking in about {t}. Is there anything you'd like to add?", "We'd like to hear your feedback about {t}.", "How are things going with {t} on your end?", "Thanks for contacting us about {t}. What has your experience been like?", "We have your message about {t}. Can you tell us a little more?", "Is there anything else we should know about {t}?", "Our team is following up on {t}. How did it go?", "We are looking into customer experiences with {t}. What's your view?", "What would you like us to know about {t}?", "We've received your feedback on {t}. Can you elaborate?", "Please let us know your thoughts on {t}.", "We'd appreciate an update on {t}.", "Could you share your experience with {t}?", "Has everything gone as expected with {t}?", "We're checking the recent changes to {t}. Any feedback?", "How have you found {t} so far?", "Do you have any comments about {t}?"]
POS=["{p}. I'd happily recommend your service.","I'm pleased that {p}.","Credit where it's due: {p}.","Finally, {p}. Much appreciated.","I wasn't expecting much, but {p}.","I've had worse elsewhere; {p}.","From my experience, {p}. Well done.","No complaints from me, {p}.","Happy to report that {p}.","I'm staying with you because {p}.","Your team deserves recognition because {p}.","It used to be a headache, but {p}.","This time {p}, so I'm satisfied.","Worth acknowledging that {p}.","After all that, {p}. Thanks for sorting it.","I appreciate the effort; {p}.","My previous provider was hopeless. Here {p}.","Glad to say {p}.","I'd choose you again given that {p}.","The difference is noticeable: {p}.","I can see the improvement now that {p}.","Actually impressed that {p}.","{p}, which is exactly what I wanted.","Good outcome for once: {p}.","For me, {p}. Keep it up.","No need to change providers when {p}.","I was sceptical, but {p}.","I'm happy with the outcome because {p}.","{p}. That's made things easier for me.","You got this right: {p}."]
NEG=["{p}. I wouldn't recommend this service.","I'm disappointed that {p}.","The problem is that {p}.","Another day and {p}.","Thanks for asking, but {p}.","My previous provider was better; {p}.","From my experience, {p}. Not good enough.","I cannot overlook the fact that {p}.","I'm still unhappy because {p}.","I'm considering leaving because {p}.","Your team needs to address the fact that {p}.","You said it would improve, yet {p}.","This time {p}, so I'm not satisfied.","Worth pointing out that {p}.","After all that, {p}. Nothing has changed.","I appreciate the reply, but {p}.","The other company got it right. Here {p}.","Sorry to say {p}.","I wouldn't choose you again given that {p}.","The problem remains: {p}.","I can't see any improvement when {p}.","Not impressed that {p}.","{p}, which isn't what I was promised.","Same poor outcome again: {p}.","For me, {p}. Please do better.","Why would I stay when {p}?","I hoped it would improve, but {p}.","I'm unhappy with the outcome because {p}.","{p}. That's made things harder for me.","You still haven't addressed this: {p}."]
NEU=["Can you tell me {q}?", "I'd like to know {q} before deciding.", "Just checking {q}.", "Thanks. Could you clarify {q}?", "I'm trying to find out {q}.", "Where can I check {q}?", "Do you have any information on {q}?", "Please confirm {q}.", "All I need to know is {q}.", "I haven't used it yet. Can you explain {q}?", "I'm comparing options at the moment. Could you tell me {q}?", "I'll have a look once I know {q}.", "Is there a page explaining {q}?", "Before I go ahead, I'd like to check {q}.", "Would you mind explaining {q}?", "No feedback yet; I'm just checking {q}.", "Can someone confirm {q} for me?", "I haven't made a decision. I need to know {q}.", "Thanks for the update. Still wondering {q}.", "I'll check with my partner once you confirm {q}.", "I saw the announcement. Where does it explain {q}?", "Could you send the information about {q}?", "I'm asking on behalf of someone else: {q}?", "Just a practical question about {q}.", "I'm not sure {q}. Can you advise?", "I'll read the details first. Where can I see {q}?", "I have no experience with it yet; can you clarify {q}?", "Could you point me to the details about {q}?", "Not decided either way. Can you confirm {q}?", "I only contacted you to ask {q}."]
def acknowledgement_scenarios(original):
 rng=random.Random(20261212);seen=set();out=[];original_b={norm(a) for a,b,c in original};original_r={norm(b) for a,b,c in original}
 def valid(b,r):return norm(b) not in original_b and norm(r) not in original_r and (norm(b),norm(r)) not in seen
 def put(b,r,y,t,f,g):
  b=b.strip();r=r.strip();seen.add((norm(b),norm(r)));out.append([b,r,y,'synthetic',f,t,g,'training_only','unreviewed'])
 # 1000 contrastive triplets; 3000 rows. Same reply, distinct context and label.
 for i in range(1000):
  while True:
   t,p,n,q=rng.choice(SCENARIOS);ack=rng.choice(ACKS);prefix=rng.choice(PREFIX);f=rng.choice(EVAL_FRAMES)
   bs=[prefix+f.format(p=p),prefix+rng.choice(FACT_FRAMES).format(q=q),prefix+f.format(p=n)]
   if all(valid(b,ack) for b in bs):break
  for y,b in enumerate(bs):put(b,ack,y,t,'context_contrast',f'CT{i+1:04d}')
 # Remaining 7000 examples: domain-specific explicit support, information and opposition.
 for y,k in enumerate([2000,3000,2000]):
  for i in range(k):
   while True:
    t,p,n,q=rng.choice(SCENARIOS);b=rng.choice(PREFIX)+rng.choice(PROMPTS).format(t=t);r=rng.choice([POS,NEU,NEG][y]).format(p=p if y==0 else n,q=q).strip()
    # Capitalise full-sentence proposition beginnings only.
    r=r[0].upper()+r[1:]
    if valid(b,r):break
   put(b,r,y,t,'scenario_composition','')
 rng.shuffle(out);assert len(out)==10000==len(seen);assert Counter(x[2] for x in out)=={0:3000,1:4000,2:3000};return out

extra="""password recovery|the reset link worked immediately|the reset link keeps expiring|how long the link stays active
direct debit|the right amount came out on time|you took the money twice|when the next payment comes out
parcel tracking|every scan matched the delivery updates|tracking still shows the wrong address|where I can see the latest scan
chat support|the agent answered all my questions|the agent closed the chat halfway through|when the live chat opens
store pickup|my order was ready when I arrived|my order was missing at the counter|where I should collect my order
email alerts|the emails arrive on time|the alerts arrive days late|how to change the email address
data rollover|my unused data carried over correctly|my unused data disappeared|how long unused data lasts
invoice delivery|the invoice arrived as agreed|the invoice never arrived|when invoices are issued
internet speed|the speed now matches my plan|the speed drops every evening|where to run a speed test
regional coverage|I can make calls along the whole route|I lose reception outside town|which towns are covered
card activation|the card worked on the first try|the app keeps rejecting my card|whether activation takes effect straight away
points redemption|my voucher came through instantly|you deducted points without sending the voucher|where I can spend the voucher
home delivery|the driver followed my instructions|the driver left my groceries at the wrong house|how to leave delivery instructions
plan changes|the new plan started on the agreed date|you moved me to the wrong plan|when I can switch plans again
ticket refunds|the entire fare was returned|you kept part of the fare without explanation|how to track a refund
phone support|someone picked up straight away|nobody answered after an hour|what time the phone lines close
accessibility support|the screen reader handles every page|the form still fails with a screen reader|which accessibility options are available
service appointments|the technician arrived on time|the technician missed the appointment again|how to reschedule the visit
online banking|the balance updates straight away|the account balance is wrong again|where the pending payments appear
replacement orders|the replacement is exactly right|the replacement has the same fault|how to track the replacement
lost property|the team found my bag the same day|you closed the report without looking into it|which desk handles lost property
order changes|the change went through immediately|the old order went through as well|when an order can be changed
eSIM setup|my eSIM connected straight away|my eSIM still refuses to connect|where to find the activation code
identity checks|the check took less than a minute|the system rejected my valid documents|which documents are accepted
address updates|the new address appears everywhere now|you keep sending bills to my old address|where to update my postal address
airport check-in|the kiosk issued my boarding pass in seconds|the kiosk printed someone else's details|when check-in closes
customer callbacks|someone called at the agreed time|no one called me back|when to expect a call
delivery fees|the charge matched the quote|you added a fee after checkout|which areas qualify for free delivery
international payments|the money arrived on schedule|the payment went to the wrong account|what exchange rate applies
mobile payments|my phone works at every terminal now|the wallet fails on every purchase|which devices are supported
collection lockers|the locker opened straight away|the code failed at the locker|how long the code stays valid
online receipts|my receipt arrived straight away|your system emailed the wrong receipt|how to download a receipt
automatic renewals|the renewal followed my settings|you renewed after I opted out|when renewal notices are sent
instalment plans|all charges match the schedule|you took two instalments on the same day|when the last instalment falls due
international calls|the calls are clear again|the sound breaks up on every call|which countries my plan includes
membership changes|the new benefits started immediately|you removed benefits I paid for|what the new membership includes
delivery substitutions|the alternatives suited my order|you sent items I specifically excluded|where I can set my preferences
balance enquiries|the balance on the receipt is correct|you are showing two different balances|where to check the available balance
travel credits|the full credit is available now|my credit vanished before the expiry date|when the credit expires
invoice corrections|you fixed the duplicate charge|the duplicate charge is still there|where to find my amended invoice"""
topics=SCENARIOS+[line.split('|') for line in extra.splitlines()]
assert len(topics)==len(set(t[0] for t in topics))==80
# Each proposition is a binary assessment. Opposite answers explicitly select
# the alternative assessment. No factual claim is inferred from mere silence.
ratings=[('good','poor'),('satisfactory','unsatisfactory'),('positive','negative'),('helpful','unhelpful'),('acceptable','unacceptable'),('excellent','terrible'),('reliable','unreliable'),('professional','unprofessional'),('fair','unfair'),('efficient','inefficient')]
questions=[
'On the subject of {t}, would you rate our service as {a}?',
'Thinking about {t}, did you find our service {a}?',
'Would you describe your experience with {t} as {a}?',
'Is “{a}” the word you would use for our service on {t}?',
'Was your experience with {t} {a} overall?',
'We are following up on {t}. Did you rate the service as {a}?',
'Can I record your assessment of our help with {t} as {a}?',
'About {t}, is it accurate to describe the service as {a}?',
'Did you mean that our service was {a} when you contacted us about {t}?',
'Just checking your feedback on {t}. Would you describe the service as {a}?']
agree=['Yes, that captures it','That is exactly how I would rate it','Right, that is my assessment','Yes, that describes my experience','Precisely, I agree with that description','Correct, that sums up my view','Yes, that rating fits','That matches my experience','Yes, I stand by that assessment','Exactly, that is how it went','That would be my rating','Yes, you have it right']
deny=['No, the exact opposite','Quite the opposite, actually','No, I would give it the opposite rating','That is the reverse of what I meant','No, reverse that assessment','The opposite is true for me','No, I would describe it the other way round','That is backwards, I meant the opposite','No, my experience was the exact reverse','Switch that to the opposite rating','You have it the wrong way round, I mean the opposite','No, the reverse is closer to my view']
uncertain=['I have no rating to give yet','I cannot judge that yet','I am still making up my mind','I need more information before rating it','I have no view on that so far','I have not used the service yet','Too early to give you a rating','I will decide after I try it','I am undecided at the moment','I would prefer to leave that blank for now','I am only asking how it works','I am waiting for more details before I decide']
rintro=['','To clarify, ','To answer your question, ','Just to be clear, ','Regarding {t}, ','On the subject of {t}, ','On the question of {t}, ','My feedback on {t}? ','My view on {t}? ','About {t}, ']
routro=['.','. I am only referring to {t}.','. This is about {t}.','. I mean the service I got with {t}.','. My answer only applies to {t}.','. I am talking about {t} here.']
def cap(s):return s[0].upper()+s[1:]
def lower(s):return s if s.startswith('I ') else s[0].lower()+s[1:]
def response(rng,bank,t):
    intro=rng.choice(rintro).format(t=t); stem=rng.choice(bank)
    if intro and not intro.endswith('? '):stem=lower(stem)
    tail=rng.choice(routro if t not in intro else ['.','.','.','. Hope that makes sense.','. Thanks for checking.'])
    return intro+stem+tail.format(t=t)
pref=['','Thanks for getting in touch. ','A quick follow-up from our team. ','We have your message. ','We are reviewing your case. ','Before we close this request, we would like to hear from you. ','Our service team is checking in. ','We are reviewing recent feedback. ']
ask=['What happened with {t}?','How did things go with {t}?','What would you like to say about {t}?','Any news on {t} from your end?','How are you getting on with {t}?','Could you update us on {t}?','What should we know about {t}?','How was the service around {t}?','What is your experience of {t}?','Can you tell us more about {t}?','Is there anything to add about {t}?','Do you have any feedback on {t}?']
polite=['','Thanks for replying. ','Just a quick update. ','Thanks for checking. ','Hi, ','Thanks. ','Regarding {t}, ','My message is about {t}. ','Following up on {t}. ','About {t}, ','Hello again. ','One more thing about {t}. ']
direct=[
['{p}. Great job.','I am pleased that {p}.','{p}. Thanks for sorting it out!','{p}. Much appreciated.','{p}. That works for me.','{p}. I am happy with the outcome.','Really glad that {p}.','{p}. You made this easy.','{p}. I would recommend you.','I had my doubts, but {p}.','{p}. No complaints here.','{p}. What a relief!','{p}. Great service this time.','I was frustrated at first. Now {p}. Thanks!','{p}. Full credit to the team.','Why would I switch when {p}?','{p}. Happy to stay with you.','{p}. That is a big improvement.','{p}. Brilliant!','{p}. Exactly what I needed.','{p}. Could not be happier.','{p}. Worth the wait.','Despite the earlier problem, {p}.','{p}. Well done.'],
['Could you explain {q}?','Do you know {q}?','All I want to check is {q}.','Please let me know {q}.','Can you tell me {q} first?','Do you have a link showing {q}?','I have a question about {q}.','I am trying to find out {q}.','Any details on {q}?','Where does it say {q}?','I have not decided. Can you confirm {q}?','Could you send me the details of {q}?','Just checking {q} before I decide.','Is there an update on {q}?','Please confirm {q} when you can.','No rating from me. I only need to know {q}.','I sent a message asking {q}.','Can anyone clarify {q}?','I would like to know {q}.','What I meant to ask was {q}.','I am comparing options. Could you tell me {q}?','What is the latest information on {q}?','I will wait until I know {q}.','I need some information on {q}.'],
['{n}. This is unacceptable.','{n}. Still waiting for help.','{n}. I am losing patience.','{n}. What a mess.','{n}. Please fix this.','{n}. I have had enough.','I appreciate the reply, but {n}.','{n}. I would not recommend you.','{n}. Terrible service.','I wish I could say otherwise, but {n}.','{n}. You have let me down.','{n}. Not happy at all.','{n}. How is this acceptable?','{n}. Fix it before I switch.','{n}. I am taking my business elsewhere.','{n}. Still no solution.','{n}. Why has nobody dealt with this?','{n}. This is getting ridiculous.','{n}. I expected better.','{n}. I want to make a complaint.','{n}. Can someone actually help?','The problem is that {n}.','{n}. Awful experience.','{n}. I regret signing up.']]
def explicit(rng,topic,y):
    t,p,n,q=topic
    intro=rng.choice(polite).format(t=t)
    clause=rng.choice(direct[y]).format(p=p,q=q,n=n)
    if intro.endswith(', '):clause=lower(clause)
    else:clause=cap(clause)
    return intro+clause

def rated_feedback(prior):
    rng=random.Random(20261213)
    forbidden_b=set(prior.brand_tweet.map(norm)); forbidden_r=set(prior.customer_reply.map(norm))
    brands=set(); pairs=set(); reps=set(); blocks=[]
    def add(t,group,method,rows):
        rows=[(b,r,y,norm(b),norm(r)) for b,r,y in rows]
        bb={v[3] for v in rows};rr={v[4] for v in rows}
        if bb&forbidden_b or bb&brands or rr&forbidden_r or rr&reps:return False
        if len(set((b,r) for _,_,_,b,r in rows))!=len(rows):return False
        if any(max(len(tok(b)),len(tok(r)))>32 for _,_,_,b,r in rows):return False
        brands.update(bb);reps.update(rr)
        for b,r,y,bn,rn in rows:
            assert (bn,rn) not in pairs
            pairs.add((bn,rn))
            blocks.append([b,r,str(y),'synthetic','',method,t,group,'train','synthetic; unreviewed',''])
        return True
    # 25 six-cell blocks per topic, balanced across all three labels.
    for j,topic in enumerate(topics):
        t=topic[0];done=0
        choices=[(x,r) for x in questions for r in ratings];rng.shuffle(choices)
        for frame,(pos,neg) in choices:
            if done==25:break
            b=[frame.format(t=t,a=x) for x in (pos,neg)]
            for tries in range(500):
                r=[response(rng,bank,t) for bank in (agree,uncertain,deny)]
                rows=[(b[i],r[k],k if i==0 else 2-k) for i in range(2) for k in range(3)]
                if add(t,f'X{j*25+done+1:04d}','crossed_rating',rows):
                    done+=1;break
        assert done==25
    # Each direct question appears with every assigned response type.
    for j,topic in enumerate(topics):
        t=topic[0];done=0
        for count in range(20000):
            if done==(38 if j%2==0 else 37):break
            b=rng.choice(pref)+rng.choice(ask).format(t=t)
            ys=[0,1,2] if done<25 else [0,2]
            rows=[(b,explicit(rng,topic,y),y) for y in ys]
            if add(t,f'D{j+1:02d}_{done+1:02d}','direct_feedback',rows):done+=1
        assert done==(38 if j%2==0 else 37)
    rng.shuffle(blocks)
    for i,row in enumerate(blocks,10001):row[4]=f'SYN{i:05d}'
    return pd.DataFrame(blocks,columns=prior.columns)


def replay(filename):
    d=load(filename)
    a=d[d.source=='original'].drop(columns=['b','r','y'])
    rows=acknowledgement_scenarios(list(a[['brand_tweet','customer_reply','stance']].itertuples(index=False,name=None)))
    m=pd.DataFrame([[u,v,str(y),s,f'SYN{i:05d}',f,t,g,'train','synthetic; unreviewed',''] for i,(u,v,y,s,f,t,g,_,_) in enumerate(rows,1)],columns=a.columns)
    full=pd.concat([a,m],ignore_index=True)
    full=pd.concat([full,rated_feedback(full)],ignore_index=True)
    pd.testing.assert_frame_equal(full,d[list(a.columns)],check_dtype=False)
    print('All 30,000 generated training records match in all 11 fields.')
if __name__=='__main__':replay(sys.argv[1])
