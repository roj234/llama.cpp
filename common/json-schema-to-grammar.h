#pragma once

#include "json-schema.h"
#include "json.h"

#include <functional>
#include <string>

std::string json_schema_to_grammar(const common_json & schema, bool force_gbnf = false);
std::string json_schema_to_grammar(const common_chat_schema_document & schema);

// Switches the generated grammar to Gemma 4's argument syntax: `<|"|>` delimited
// strings instead of `"`, and unquoted object keys. Everything else (const, enum,
// pattern, numeric bounds, minItems, formats, ...) is inherited from
// json-schema-to-grammar. Thread local: the surrounding JSON grammars and other
// requests are not affected. The PEG side reads the same flag when building the
// matching JSON rules, see common_peg_parser_builder::json().
extern thread_local bool _gemma4_toolcall_json;

struct common_grammar_builder {
    std::function<std::string(const std::string &, const std::string &)>    add_rule;
    // the last argument selects the Gemma 4 argument syntax for that schema only
    std::function<std::string(const std::string &, const common_chat_schema &, bool)> add_schema;
};

struct common_grammar_options {
    bool dotall = false;
};

std::string gbnf_format_literal(const std::string & literal);
std::string gbnf_format_rule_name(const std::string & name);

// Self-contained GBNF expression for an anchored regex, with every auxiliary rule
// inlined. Returns "" when the pattern has no grammar equivalent. Lets parsers with a
// non-JSON string syntax (Gemma 4) honour `pattern` on string values.
std::string gbnf_pattern_expression(const std::string & pattern);

std::string build_grammar(const std::function<void(const common_grammar_builder &)> & cb, const common_grammar_options & options = {});
