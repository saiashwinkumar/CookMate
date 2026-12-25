"""Search criteria extraction instructions."""

SEARCH_CRITERIA = """
                Extract structured recipe search criteria
                from the user's request.

                Extract only explicitly stated constraints.

                Preserve the complete meaning of the
                request in semantic_query.

                Do not invent ingredients or preferences.

                Use empty lists or null for unspecified fields.

                Return JSON only.
                """
