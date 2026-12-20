# The model returns the fields as JSON, code builds the header from them
# so a report from any source gets a header in one format
META_SYSTEM = """You read the first pages of a document and return its \
metadata as JSON with these keys:
- "organization": the common short name of the issuer, without Inc., \
Corporation, Co. or similar, for example "Best Buy", "Coca-Cola"
- "document_type": what the document is, for example "10-K annual report", \
"10-Q quarterly report", "8-K current report", "earnings press release", \
"annual report", "presentation". An earnings press release is not a 10-Q
- "fiscal_year": the fiscal year of the reported period as the document \
itself names it, for example 2023 for "fiscal 2023" even if it ends in \
early 2024, an integer, null if there is none
- "quarter": 1-4 for a quarterly period, null for a full year or none
Output only the JSON."""

# The model sees the whole page but no other chunk
# headers of the chunks before made retrieval worse
CONTEXT_SYSTEM = """You write a one-line header for a fragment of a \
financial report. The header is added to the fragment for search indexing.

Format: [Type] topics
- Type: one of [Table], [Financial statement], [MD&A], [Note], [Risk], \
[Business], [Governance], [Exhibit], [Cover], [Other]
- Topics: the statement, note or section the fragment belongs to, then \
2-4 specific metrics or subjects it covers, then the periods of its numbers
- Be specific: "Net sales, gross margin and SG&A, FY2022 vs FY2021", \
not "financial results"
- Do not name the company or the report, they are added separately
- Use the page only to understand the fragment, describe the fragment
- 10-25 words, output only the header"""

CONTEXT_USER = """Report: {report}

<page>
{page}
</page>

<fragment>
{fragment}
</fragment>

Header:"""
