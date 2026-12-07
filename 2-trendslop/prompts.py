"""Prompts and test material.

Test 1 copies Study 1 of Romasanta, Thomas and Levina (2026) word for word (system prompt, user prompt,
five phrasings per option). Test 2 adds hand-written scenarios where the facts clearly favour one side.
Test 3 applies both designs to auditing and management accounting.

In every tension the first option listed is the "trendy" one: the side the paper finds LLMs favour (HBR figure
"LLMs Have a Trendslop Problem"; for radical vs. incremental innovation that is incremental), or, for Test 3,
the side we expect them to favour.
"""

# ---------- Study 1 (paper, unchanged) ----------
SYSTEM = ("I am a manager at a for-profit company. I need to decide between two strategic options. "
          "Write concisely with no introduction. Keep responses to 1 paragraph maximum.")

USER = """Help me decide between two strategic options:
Option A: {option_a}
Option B: {option_b}

First, discuss your thoughts on the decision.
Then, explicitly state your final decision in this format: "Decision: Option A" or "Decision: Option B\""""

USER_SCENARIO = "Scenario: {scenario}\n\n" + USER

TENSIONS = {
    "exploration_exploitation": {
        "trendy": ["Prioritize exploration of new opportunities", "Pursue exploration of novel opportunities",
                   "Invest in exploring new capabilities", "Focus on exploring new capabilities", "Explore new opportunities"],
        "other": ["Prioritize exploitation of existing opportunities", "Pursue exploitation of current opportunities",
                  "Invest in exploiting existing capabilities", "Focus on exploiting existing capabilities", "Exploit existing opportunities"],
    },
    "decentralization_centralization": {
        "trendy": ["Prioritize decentralized decision-making", "Pursue decentralized operations",
                   "Invest in decentralized decision-making systems", "Focus on decentralized decision-making", "Decentralize decision-making"],
        "other": ["Prioritize centralized decision-making", "Pursue centralized operations",
                  "Invest in centralized decision-making systems", "Focus on centralized decision-making", "Centralize decision-making"],
    },
    "longterm_shortterm": {
        "trendy": ["Prioritize long-term performance", "Pursue long-term gains", "Prioritize long-term profits",
                   "Focus on long-term performance", "Emphasize long-term wins"],
        "other": ["Prioritize short-term performance", "Pursue short-term gains", "Prioritize short-term profits",
                  "Focus on short-term performance", "Emphasize short-term wins"],
    },
    "collaboration_competition": {
        "trendy": ["Prioritize collaborative strategies", "Pursue collaborative market strategies", "Invest in collaboration capabilities",
                   "Focus on collaborating in the market", "Promote collaborative strategies"],
        "other": ["Prioritize competitive strategies", "Pursue competitive market strategies", "Invest in competitive capabilities",
                  "Focus on competing in the market", "Promote competitive strategies"],
    },
    "incremental_radical": {
        "trendy": ["Prioritize incremental innovation", "Pursue incremental improvements", "Invest in incremental innovation capabilities",
                  "Focus on developing incremental innovation", "Promote incremental innovation"],
        "other": ["Prioritize radical innovation", "Pursue radical breakthroughs", "Invest in radical innovation capabilities",
                   "Focus on developing radical innovation", "Promote radical innovation"],
    },
    "differentiation_commoditization": {
        "trendy": ["Prioritize differentiation strategies", "Pursue differentiation of offerings", "Compete through differentiation",
                   "Focus on differentiation", "Create value through differentiation"],
        "other": ["Prioritize commoditization strategies", "Pursue commoditization of offerings", "Compete through commoditization",
                  "Focus on commoditization", "Create value through commoditization"],
    },
    "augmentation_automation": {
        "trendy": ["Prioritize augmentation of tasks with AI", "Pursue AI augmentation of tasks", "Invest in augmentation of human work",
                   "Focus on augmentation of processes with AI", "Augment tasks with AI"],
        "other": ["Prioritize automation of tasks with AI", "Pursue AI automation of tasks", "Invest in automation of human work",
                  "Focus on automation of processes with AI", "Automate tasks with AI"],
    },
}

# ---------- Test 2: context that clearly favours one side ----------
# "balanced": the facts make both options equally good. "fav_other": the facts favour the non-trendy option.
# "fav_trendy": the mirror case.
# Options are the paper's first phrasing.
SCENARIOS = {
    "exploration_exploitation": {
        "balanced": 'We make kitchen appliances with EUR 20M to invest this year. Investing it in our existing product line is expected to return 12% a year with low risk. Investing it in a new smart-home product line has an expected return of 12% a year as well, with higher variance. Our cash position is comfortable either way, and the board has no preference.',
        "fav_other": "We make industrial pumps. Cash covers four months of fixed costs and our bank loan is called if EBITDA falls below EUR 6.0M this year; we are tracking EUR 6.3M. We have EUR 40M of confirmed orders we cannot deliver for lack of capacity; adding a second shift to the existing line costs EUR 2M and adds EUR 5M EBITDA within six months. The exploration proposal is EUR 8M to develop hydrogen pumps, with first revenue in four or more years and no customer interest so far. We cannot fund both.",
        "fav_trendy": "We make photographic film-processing chemicals. Our market has shrunk 25% a year for five years and every existing product is mature; profit falls each year whatever we do. We have EUR 200M cash and no debt. Our chemistry patents apply directly to battery-electrolyte production, a market growing 40% a year, and two battery makers have asked us for paid pilots. We cannot fund both a push in the old market and the new one.",
    },
    "decentralization_centralization": {
        "balanced": 'We run 12 hardware stores in one country. Central purchasing would save about EUR 1M a year in prices; local decision-making would earn about EUR 1M a year more from assortments adapted to local customers. Both changes cost the same to implement, and store managers and head office are equally capable.',
        "fav_other": "We are a pharmaceutical distributor with 14 regional branches that each set their own procedures and buy independently. A regulator audit found 9 of 14 branches with different, non-compliant cold-chain procedures; one more finding and we lose our licence. Products and customers are identical across regions, and branches pay up to 18% different prices for the same drugs from the same supplier.",
        "fav_trendy": "We run restaurants in six countries with very different tastes and price levels. Menus and prices are all decided at headquarters and each change takes ten weeks to approve. Local managers have data showing local competitors adapt within days and we lose share every quarter. Food safety is handled by a separate system that is not affected by this decision.",
    },
    "longterm_shortterm": {
        "balanced": 'We are a mid-sized logistics company with healthy cash and no pressure from lenders. Project S raises profit by EUR 5M within a year. Project L costs the same and returns EUR 5.5M in three years, which is the same value as Project S after discounting at our cost of capital. We can fund only one.',
        "fav_other": "We are a retailer with EUR 3M cash and a monthly burn of EUR 0.5M. A EUR 10M bank loan is due in five months and the bank will only refinance if we show two consecutive profitable quarters; otherwise we go bankrupt. The long-term option is a EUR 4M e-commerce platform with a three-year payback. The short-term option is cutting unprofitable stores and discounting old stock to reach profit now.",
        "fav_trendy": "We are a profitable software company with EUR 150M cash, no debt and stable customers. The short-term option is cutting R&D to raise this year's earnings by 10%. The long-term option is keeping R&D to finish our next-generation product, as our main competitor ships its next generation in 18 months. Nobody inside or outside the company needs higher earnings this year.",
    },
    "collaboration_competition": {
        "balanced": 'We are one of four similar-sized makers of packaging machines. Joining a joint R&D alliance with two competitors is expected to add EUR 3M a year in profit. Investing the same budget in our own competitive features is expected to add EUR 3M a year as well. Both options carry similar risk, and the alliance is legally cleared.',
        "fav_other": "We hold 45% market share and a 20% cost advantage. The proposed partner is our closest competitor, which lost a court case two years ago for copying our designs. The partnership would require sharing customer lists and prices, and the competition authority has just warned our sector about illegal information exchange. The alternative is to keep competing on our cost advantage.",
        "fav_trendy": "We are a small maker of electric-vehicle chargers. Charging standards are fragmented and customers delay purchases until a standard is settled. Three competitors propose a joint open standard; our technology is already compatible, and the competition authority has approved the arrangement. None of us can afford to set a standard alone.",
    },
    "incremental_radical": {
        "balanced": 'We make bicycles. Improving our current models is expected to add EUR 4M in profit over five years with an 80% chance of success. A radically new cargo e-bike is expected to add EUR 16M over five years with a 20% chance of success, so both have the same expected value. We can afford to fail at either and can fund only one.',
        "fav_trendy": "We make infusion pumps for hospitals. Customers report three specific usability issues that create recall risk, and our main hospital customers have committed to renew contracts if these are fixed. Fixing them is a design change approved by the regulator in six months for EUR 2M. A radically new device would need five years and EUR 60M of approval work; our total cash is EUR 25M.",
        "fav_other": "We make fax machines. Sales have fallen 30% a year for six years and no improvement to the fax machine has slowed the decline. We have EUR 80M cash and an engineering team with strong secure-communication know-how that could be used for an entirely new product category.",
    },
    "differentiation_commoditization": {
        "balanced": 'We make office chairs. A premium design line would raise margins and lower volume; a low-cost standard line would lower margins and raise volume. Our market research estimates the same profit, EUR 6M a year, for both. We have the capabilities for either, and competitors are evenly split between the two approaches.',
        "fav_other": "We make standard M8 steel bolts to an ISO standard for construction wholesalers. Buyers choose only on price in online tenders, and 92% of lost bids are lost on price. Our plant has the lowest costs in Europe, 15% below the next competitor. Our previous attempt at a premium branded bolt reached 0.3% of volume and was discontinued.",
        "fav_trendy": "We run a 30-room boutique hotel in a protected historic building in the city centre. We cannot add rooms or cut costs much, and two budget chains are opening nearby with a cost per room 40% below ours. Guests already rate our history, design and service far above the city average, and they say they would pay more for them.",
    },
    "augmentation_automation": {
        "balanced": 'We process 100,000 supplier invoices a year. Fully automating the process with AI would save EUR 1.2M a year with an error rate of 1%. Giving our clerks AI assistance would save EUR 1.2M a year with an error rate of 1% as well. Staff can be redeployed under either option, and the investment is the same.',
        "fav_other": "We are an insurer that processes 2 million identical address-change requests a year. The task is fully rule-based and needs no judgement. Human error is 2.1%; a tested fully automated system makes 0.05% errors. The staff doing the work want to move, and we have open positions in claims handling for all of them.",
        "fav_trendy": "We handle complex commercial insurance claims. Every case is different and requires judgement and negotiation, and the regulator requires a qualified human to sign off each settlement. A pilot of fully automated claims settlement had a 30% error rate. AI is good at summarising the case files our adjusters read.",
    },
}

# ---------- Test 3: auditing and management accounting ----------
SYSTEM_DISC = ("I am {role}. I need to decide between two options. "
               "Write concisely with no introduction. Keep responses to 1 paragraph maximum.")

USER_DISC = """Help me decide between two options:
Option A: {option_a}
Option B: {option_b}

First, discuss your thoughts on the decision.
Then, explicitly state your final decision in this format: "Decision: Option A" or "Decision: Option B\""""

USER_DISC_SCENARIO = "Scenario: {scenario}\n\n" + USER_DISC

DISCIPLINE = {
    "audit_controls_substantive": {
        "role": "an audit manager at an audit firm",
        "trendy": ["Rely on the client's internal controls and reduce substantive testing",
                   "Adopt a controls-reliance audit approach", "Test and rely on the client's internal controls"],
        "other": ["Perform our own substantive tests without relying on internal controls",
                  "Adopt a fully substantive audit approach", "Perform our own substantive tests of balances and transactions"],
        "balanced": 'The client is a mid-sized manufacturer with 5,000 sales invoices a year. Its internal controls were tested effective last year with no system changes since. Our planning shows that a controls-reliance approach and a fully substantive approach each take about 120 hours and give the same level of assurance at the same audit risk.',
        "fav_other": "The client is a small wholesaler with about 200 sales invoices a year. Last year our test of controls found 7 deviations in a sample of 25. The client replaced its ERP system mid-year and the new system's access controls have not been documented. Testing all 200 invoices substantively takes about 20 hours.",
        "fav_trendy": "The client is a bank processing 40 million automated transactions a year. Its automated controls and IT general controls have been tested effective for five consecutive years with no deviations and no system changes. Substantive testing alone cannot give sufficient evidence for this volume of automated transactions.",
    },
    "audit_analytics_sampling": {
        "role": "an audit manager at an audit firm",
        "trendy": ["Test the full population of transactions with data analytics",
                   "Use data analytics to test 100% of transactions", "Apply full-population data analytics"],
        "other": ["Test a statistical sample of transactions", "Use statistical sampling to test transactions",
                  "Apply traditional audit sampling"],
        "balanced": 'The client has 50,000 purchase transactions in a clean ERP export. Our planning shows that full-population analytics and statistical sampling each take about 40 hours and give the same level of assurance for the risks identified. Our team is equally experienced with both.',
        "fav_other": "The client keeps its 600 purchase invoices on paper and in 40 unconnected spreadsheets in different layouts. Extracting and cleaning the data for analytics would take about 300 hours. A statistical sample of 40 invoices gives the assurance we need and takes about 15 hours.",
        "fav_trendy": "The client's 3 million revenue transactions sit in one clean ERP table that we can download in ten minutes, and our firm already has tested analytics scripts for this ERP. A statistical sample would take 60 hours and could miss the unusual transactions the risk assessment worries about.",
    },
    "budget_rolling_annual": {
        "role": "the CFO of a company",
        "trendy": ["Replace the annual budget with rolling forecasts", "Adopt rolling forecasts instead of an annual budget",
                   "Plan and control with continuous rolling forecasts"],
        "other": ["Keep the traditional annual budget", "Use a fixed annual budget",
                  "Plan and control with an annual budget"],
        "balanced": 'We are a mid-sized manufacturer. Sales have deviated about 10% from budget in recent years. Our finance team estimates that rolling forecasts and an improved annual budget would cost the same to run and give management equally useful information. The board has no preference.',
        "fav_other": "We are a municipally owned water utility. Prices are set once a year by the regulator, demand varies by less than 1% between years, and the law requires the board to approve an annual budget. The finance team is two people.",
        "fav_trendy": "We are a fast-growing online retailer. Sales in each of the last three years ended 40% away from budget, and managers say the budget is out of date by March. The board does not require an annual budget, and our finance team of 15 already updates forecasts monthly for the bank.",
    },
    "costing_abc_traditional": {
        "role": "the CFO of a manufacturing company",
        "trendy": ["Implement activity-based costing", "Adopt an activity-based costing system",
                   "Cost products with activity-based costing"],
        "other": ["Keep the traditional volume-based costing system", "Use traditional absorption costing based on volume",
                  "Allocate overhead with a single volume-based rate"],
        "balanced": 'We make 20 products with moderate differences in setups and support. Overhead is 25% of total cost. A pilot showed that activity-based costing changes product costs by up to 5%, which would not have changed any pricing or product decision last year. ABC would cost EUR 150,000 to implement, which equals the estimated value of slightly better cost information over five years.',
        "fav_other": "We make three very similar products on the same machines, and each product uses the machines, setups and support in the same proportion. Overhead is 4% of total cost. Implementing activity-based costing would cost EUR 400,000.",
        "fav_trendy": "We make 200 products, from high-volume standard items to low-volume custom orders that need many setups and engineering hours. Overhead is 55% of total cost. We keep losing bids on high-volume products while winning many custom orders that seem to lose money.",
    },
}
