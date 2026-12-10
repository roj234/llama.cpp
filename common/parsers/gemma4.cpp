#include "parsers.h"

#include "json-schema-to-grammar.h"
#include "log.h"

#include <algorithm>
#include <cctype>
#include <optional>

namespace {

using gemma4 = common_chat_peg_gemma4_mapper;

// Gemma 4 value parsers
void gemma4_value_rules(common_chat_peg_builder & p) {
    // The tags are what gemma4_to_json() in the mapper reads, the rules may wrap them freely.
    auto string_delim = p.token("<|\"|>");

    p.rule("gemma4-string", p.tag(gemma4::STRING, string_delim + p.tag(gemma4::STRING_CONTENT, p.until(string_delim)) + string_delim));

    p.rule("gemma4-bool", p.tag(gemma4::BOOL, p.json_bool()));

    p.rule("gemma4-null", p.tag(gemma4::NULL_, p.json_null()));

    p.rule("gemma4-number", p.tag(gemma4::NUMBER, p.json_number()));

    // Keys are bare in the template, but Gemma 4 occasionally wraps them in quotes
    p.rule("gemma4-dict-key", p.tag(gemma4::DICT_KEY, p.choice({
        string_delim + p.tag(gemma4::DICT_KEY_NAME, p.until(string_delim)) + string_delim,
        p.literal("\"") + p.tag(gemma4::DICT_KEY_NAME, p.chars("[^\"]", 1, -1)) + p.literal("\""),
        p.literal("'") + p.tag(gemma4::DICT_KEY_NAME, p.chars("[^']", 1, -1)) + p.literal("'"),
        p.tag(gemma4::DICT_KEY_NAME, p.chars("[^:}]", 1, -1)),
    }) + p.literal(":")));

    p.rule("gemma4-dict-kv", p.tag(gemma4::DICT_KV, p.ref("gemma4-dict-key") + p.space() + p.ref("gemma4-value")));

    p.rule("gemma4-dict", [&]() {
        auto ws = p.space();
        auto member = p.ref("gemma4-dict-kv");
        auto members = p.sequence({member, p.zero_or_more(p.sequence({p.literal(","), ws, member}))});
        return p.tag(gemma4::DICT, p.sequence({
            p.literal("{"), ws,
            p.choice({p.literal("}"), p.sequence({members, ws, p.literal("}")})})
        }));
    });

    p.rule("gemma4-array", [&]() {
        auto ws = p.space();
        auto value = p.ref("gemma4-value");
        auto elements = p.sequence({value, p.zero_or_more(p.sequence({p.literal(","), ws, value}))});
        return p.tag(gemma4::ARRAY, p.sequence({
            p.literal("["), ws,
            p.choice({p.literal("]"), p.sequence({elements, ws, p.literal("]")})})
        }));
    });

    p.rule("gemma4-value", [&]() {
        return p.choice({
            p.ref("gemma4-string"), p.ref("gemma4-dict"), p.ref("gemma4-array"),
            p.ref("gemma4-number"), p.ref("gemma4-bool"), p.ref("gemma4-null")
        });
    });
}

}  // namespace

common_chat_params common_chat_params_init_gemma4(const common_chat_template &    tmpl,
                                                         const autoparser::generation_params & inputs) {
    common_chat_params data;

    data.prompt            = common_chat_template_direct_apply_impl(tmpl, inputs);
    data.generation_prompt = common_chat_template_generation_prompt_impl(tmpl, inputs);

    if (inputs.add_generation_prompt && string_ends_with(data.prompt.str(), "<turn|>\n")) {
        // This may happen if the model generates content + tool_call, the
        // template does not add the model's next turn and confuses the model
        // from emitting its proper reasoning token sequence.
        data.generation_prompt = "<|turn>model\n";
        data.prompt.append(data.generation_prompt);
    }

    data.message_delimiters = {
        { COMMON_CHAT_ROLE_USER,      "<|turn>user"  },
        { COMMON_CHAT_ROLE_ASSISTANT, "<|turn>model" },
    };

    data.format            = COMMON_CHAT_FORMAT_PEG_GEMMA4;
    data.supports_thinking  = true;
    data.thinking_start_tag = "<|channel>thought";
    // a tool call may start before the thought channel is closed; <channel|> stays first, the budget sampler forces it
    data.thinking_end_tags  = {"<channel|>", "<|tool_call>"};

    data.preserved_tokens = {
        "<|channel>",
        "<channel|>",
        "<|tool_call>",
        "<tool_call|>",
        "<|turn>",
    };

    auto has_tools           = inputs.tools.is_array() && !inputs.tools.empty();
    auto has_response_format = !inputs.json_schema.is_null() && inputs.json_schema.is_object();
    auto include_grammar     = has_response_format || (has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE);

    if (inputs.has_continuation()) {
        const auto & msg = inputs.continue_msg;

        data.generation_prompt = string_ends_with(data.prompt.str(), "<turn|>\n") ? "<|turn>model\n" : "";
        data.generation_prompt += "<|channel>thought\n" + msg.reasoning_content;
        if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
            data.generation_prompt += "<channel|>";
            // The grammar expects the JSON code fence in front of the response body, but clients
            // prefill only the JSON they already know. Add the missing fence so that the prompt
            // and the grammar stay in sync - otherwise the grammar sampler rejects the prefill.
            auto content = msg.render_content();
            size_t first = content.find_first_not_of(" \t\r\n");
            if (has_response_format && (first == std::string::npos || content.compare(first, 3, "```") != 0)) {
                data.generation_prompt += "```json";
            }
            data.generation_prompt += content;
        }

        data.prompt.append(data.generation_prompt);
    }
    auto extract_reasoning   = inputs.reasoning_format != COMMON_REASONING_FORMAT_NONE;

    data.parser = build_chat_peg_parser(inputs.specials, [&](common_chat_peg_builder & p) {
        auto start = p.rule("start", p.optional(p.token("<|turn>") + p.literal("model\n")));
        auto channel_start = p.token("<|channel>");
        auto channel_end = p.token("<channel|>");
        auto think_start = channel_start + p.literal("thought");
        auto tool_call_start = p.token("<|tool_call>");
        // the model may start a tool call before closing the thought channel
        auto think_end = channel_end | p.peek(tool_call_start);

        if (extract_reasoning) {
            p.rule("thought", think_start + p.space() + p.reasoning(p.until(channel_end | tool_call_start)) + think_end);
        } else {
            p.rule("thought", p.content(think_start + p.space() + p.until(channel_end | tool_call_start) + think_end));
        }

        auto consume_empty_channels = p.gbnf(p.zero_or_more(channel_start + p.negate(p.literal("thought"))), "");
        auto thought = (p.peek(channel_start) + consume_empty_channels + p.ref("thought")) | p.negate(channel_start);

        if (has_response_format) {
            auto response_format = p.literal("```json") <<
                p.content(p.schema(p.json(), "response-format-schema", inputs.json_schema)) <<
                p.literal("```");
            return start + p.optional(thought) + response_format;
        }

        if (has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE) {
            gemma4_value_rules(p);

            auto tool_choice = p.choice();

            foreach_function(inputs.tools, [&](size_t tool_index, const json & tool) {
                const auto & function = tool.at("function");
                std::string  name     = function.at("name");

                // Arguments are generated by json-schema-to-grammar in the Gemma 4 dialect,
                // so pattern, const, enum, numeric bounds, minItems, ... all apply. The generic
                // dict is used when the parameter schema cannot be converted.
                auto args = p.ref("gemma4-dict");
                try {
                    _gemma4_toolcall_json = true;
                    auto json_peg = p.json();
                    _gemma4_toolcall_json = false;
                    args = p.schema(json_peg, "tool-" + std::to_string(tool_index) + "-args",
                        common_chat_tool_parameters(function), false, true);
                } catch (const std::exception & e) {
                    _gemma4_toolcall_json = false;
                    LOG_WRN("%s: tool %s uses the generic argument parser: %s\n", __func__, name.c_str(), e.what());
                }

                tool_choice |= p.rule("tool-" + std::to_string(tool_index), p.tool(p.sequence({
                    p.tool_open(p.tool_name(p.literal(name)) + p.peek(p.literal("{"))),
                    p.tool_args(args),
                })));
            });

            auto tool_call_rest = p.literal("call:") + tool_choice + p.token("<tool_call|>");
            auto tool_call      = p.rule("tool-call", tool_call_start + tool_call_rest);
            auto more           = inputs.parallel_tool_calls ? p.zero_or_more(tool_call) : p.eps();

            auto tool_calls = p.trigger_rule("tool-calls", tool_call_start, tool_call_rest + more);

            if (inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED) {
                return start + thought + tool_calls;
            }

            auto scan_to_toolcall = p.rule("scan-to-toolcall", p.until(tool_call_start));
            auto content = p.rule("content", p.content(p.until(channel_start | channel_end | tool_call_start)));
            auto message = p.rule("message", thought + content);
            return start + p.zero_or_more(message) + scan_to_toolcall + p.optional(tool_calls);
        }

        // Gemma 4 may emit an extra <|channel>thought\n<channel|> at the end of the content. It may
        // also emit a single trailing <channel|> token. Consume all complete reasoning blocks and
        // then stop at the first unmatched <channel|> token.
        auto content = p.rule("content", p.content(p.until(channel_start | channel_end)));
        auto message = p.rule("message", thought + content);
        return start + p.one_or_more(message);
    });

    if (include_grammar) {
        data.grammar_lazy = false;
        data.grammar      = build_grammar([&](const common_grammar_builder & builder) {
            data.parser.build_grammar(builder, !(has_response_format || (has_tools && inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED)));
        });
    }

    return data;
}
