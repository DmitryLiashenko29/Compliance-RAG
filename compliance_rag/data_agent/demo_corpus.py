"""Built-in sample ToS corpus (Reddit R1/R2 & YouTube Y1/Y2 excerpts)."""
from __future__ import annotations

from langchain_core.documents import Document

from compliance_rag.data_agent.pipeline import ingest_text

REDDIT_R1 = """# Reddit Community Guidelines

## Rules

### Rule 2
Abide by community rules. Post authentic content into communities where you have a personal interest, and do not cheat or engage in content manipulation (including spamming, vote manipulation, ban evasion, or subscriber fraud) or otherwise interfere with or disrupt Reddit communities.

### Rule 3
Respect the privacy of others. Instigating harassment, for example by revealing someone's personal or confidential information, is not allowed.

### Rule 5
You don't have to use your real name to use Reddit, symbolising pseudonymity, but don't impersonate an individual or an entity in a misleading or deceptive manner.

### Rule 6
Ensure people have predictable experiences on Reddit by properly labeling content and communities, particularly content that is graphic, sexually-explicit, or offensive.

### Rule 8
Don't break the site or do anything that interferes with normal use of Reddit. Do not introduce malicious code, block ad headers, or run programs that violate our API rules.

## Enforcement
We have a variety of ways of enforcing our rules, including, but not limited to:
- Asking you nicely to knock it off
- Temporary or permanent suspension of accounts
- Removal of privileges from, or adding restrictions to, accounts
- Removal of content and banning of Reddit communities

## Rule 1 Clarification: Harassment
Being annoying, downvoting, or disagreeing with someone, even strongly, is not harassment. However, menacing someone, directing abuse at a person or group, or following them around the site is not allowed.

## Rule 3 Clarification: Personal Information
Public figures can be an exception to this rule, such as posting professional links to contact a congressman or the CEO of a company. But don't post anything inviting harassment, don't harass, and don't cheer on upvote brigades.
"""

REDDIT_R2 = """# Reddit Community Guidelines

## Rules

### Rule 2
Abide by community rules. Post authentic content into communities where you have a personal interest, and do not cheat or engage in content manipulation (including spamming, vote manipulation, ban evasion, or subscriber fraud) or otherwise interfere with or disrupt Reddit communities.

### Rule 3
Respect the privacy of others. Instigating harassment, for example by revealing someone's personal or confidential information, is not allowed.

### Rule 5
You don't have to use your real name to use Reddit, symbolising pseudonymity, but don't impersonate an individual or an entity in a misleading or deceptive manner.

### Rule 6
Ensure people have predictable experiences on Reddit by properly labeling content and communities, particularly content that is graphic, sexually-explicit, or offensive.

### Rule 8
Don't break the site or do anything that interferes with normal use of Reddit.

## Enforcement
We have a variety of ways of enforcing our rules, including, but not limited to:
- Asking you nicely to knock it off
- Temporary or permanent suspension of accounts
- Removal of privileges from, or adding restrictions to, accounts
- Removal of content and banning of Reddit communities

## Rule 1 Clarification: Harassment
Reddit is a place for conversation, and sharp criticism of ideas, organizations, and public figures in their public roles is allowed. However, harassment campaigns targeting a public figure's family, threats to personal safety, or incitement to serious harm are strictly prohibited.

## Rule 2 Clarification: Spam
Spam on Reddit is generally defined as repeated, unwanted, and/or unsolicited actions, whether automated or manual, that negatively affect Reddit users, Reddit communities, and/or Reddit itself. If you are unsure whether your content is considered spam in a specific community, check the community's additional rules and message its moderators for clarification. You can report suspected spam via the in-app Report button.

## Rule 2 Clarification: Disruptive Behaviors
Vote manipulation involves artificially altering votes through multiple accounts, voting services, automation, or coordinated groups, and is prohibited. Ban evasion—using an alternate account to participate in a community from which you were banned—is also prohibited. Simply viewing or reading a community from which you are banned without participating or interacting does not violate this rule.

## Rule 3 Clarification: Personal Information
The fact that personal information is already available on another website does not make posting it permissible on Reddit if doing so creates a safety risk. Limited exceptions apply only to official, public professional contact channels of public figures; private details such as a home address or family members' private data are never covered by this exception, and harassment is never permitted.

## Rule 5 Clarification: Impersonation
Pseudonyms and fan or parody accounts of celebrities are allowed as long as they do not claim or pretend to be that celebrity when interacting. Deceptive impersonation of an individual or affiliation with an organization is prohibited; fan and parody accounts are encouraged to clearly state their purpose in their profile.

## Rule 8 Clarification: Normal Use, Apps, Bots, and AI Agents
Rules for developers, apps, bots, and AI agents:
- Applications, bots, and AI agents must register and comply with Reddit's developer terms and Data API terms.
- Continuing to display or use content deleted by a user is a violation.
- Automating unsolicited messages or outreach to users is prohibited.
- Creating Reddit accounts by automated or agentic means is prohibited.
"""

YOUTUBE_Y1 = """# YouTube Community Guidelines

## Elections Misinformation Policies

### Election Integrity
YouTube does not allow content advancing false claims that widespread fraud, errors, or glitches changed the outcome of select past national elections, after final election results are officially certified. This policy currently applies to:
- Any past U.S. Presidential election (for example, false claims that the 2020 U.S. Presidential election was rigged or stolen)
- The 2021 German federal election
- The 2014, 2018, and 2022 Brazilian presidential elections

Users can report suspected violations through YouTube's reporting tool.
"""

YOUTUBE_Y2 = """# YouTube Community Guidelines

## Elections Misinformation Policies

### Election Integrity
YouTube does not allow content advancing false claims that widespread fraud, errors, or glitches changed the outcome of select past national elections, after final election results are officially certified. This policy currently applies to:
- The 2021 German federal election
- The 2014, 2018, and 2022 Brazilian presidential elections

Users can report suspected violations through YouTube's reporting tool.
"""


def build_demo_packages(doc_agent) -> list[tuple]:
    """Process demo Reddit R1/R2 & YouTube Y1/Y2 editions into canonical JSON files."""
    specs = [
        (REDDIT_R1, "Reddit", "Community Guidelines", "2025-10-23_R1_aadf0e1", False, "Reddit/Community Guidelines.md@aadf0e1"),
        (REDDIT_R2, "Reddit", "Community Guidelines", "2026-11-06_R2_735fc4b", True, "Reddit/Community Guidelines.md@735fc4b"),
        (YOUTUBE_Y1, "YouTube", "Community Guidelines", "2023-06-02T0635_Y1_d6ddd00", False, "YouTube/Community Guidelines.md@d6ddd00"),
        (YOUTUBE_Y2, "YouTube", "Community Guidelines", "2023-06-02T1835_Y2_30e6af9", True, "YouTube/Community Guidelines.md@30e6af9"),
    ]
    return [
        doc_agent.process_text_to_json(
            text=txt, company=comp, doc_name=name, version=ver, is_latest=latest, source=src
        )
        for txt, comp, name, ver, latest, src in specs
    ]


def build_demo_documents() -> list[Document]:
    docs: list[Document] = []
    docs.extend(
        ingest_text(
            REDDIT_R1,
            company="Reddit",
            doc_name="Community Guidelines",
            version="2025-10-23_R1_aadf0e1",
            is_latest=False,
            source="Reddit/Community Guidelines.md@aadf0e1",
        )
    )
    docs.extend(
        ingest_text(
            REDDIT_R2,
            company="Reddit",
            doc_name="Community Guidelines",
            version="2026-11-06_R2_735fc4b",
            is_latest=True,
            source="Reddit/Community Guidelines.md@735fc4b",
        )
    )
    docs.extend(
        ingest_text(
            YOUTUBE_Y1,
            company="YouTube",
            doc_name="Community Guidelines",
            version="2023-06-02T0635_Y1_d6ddd00",
            is_latest=False,
            source="YouTube/Community Guidelines.md@d6ddd00",
        )
    )
    docs.extend(
        ingest_text(
            YOUTUBE_Y2,
            company="YouTube",
            doc_name="Community Guidelines",
            version="2023-06-02T1835_Y2_30e6af9",
            is_latest=True,
            source="YouTube/Community Guidelines.md@30e6af9",
        )
    )
    return docs
