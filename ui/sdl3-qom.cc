/*
 * QEMU SDL3 display: QOM explorer.
 *
 * Browses the QOM composition tree with qom-list and shows each object's
 * properties with qom-get. Booleans, numbers and strings can be edited,
 * which sets them with qom-set.
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or later.
 * See the COPYING file in the top-level directory.
 */

#include "sdl3-qom.h"

#include <map>
#include <string>
#include <vector>

#include "imgui.h"
#include "sdl3-qmp.h"

namespace {

using sdl3::Json;

struct Property {
    std::string name;
    std::string type;
    bool fetched;
    bool ok;
    Json value;
    std::string error;
    char edit[256];
};

struct Node {
    bool listed;
    std::string error;
    std::vector<std::pair<std::string, std::string>> children; /* name, type */
    std::vector<Property> props;
};

std::map<std::string, Node> nodes;
char filter[64];
bool auto_refresh;
double last_refresh;

std::string join(const std::string &path, const std::string &name)
{
    return path == "/" ? "/" + name : path + "/" + name;
}

bool is_child(const std::string &type)
{
    return type.compare(0, 6, "child<") == 0;
}

Node &node(const std::string &path)
{
    Node &n = nodes[path];
    if (n.listed) {
        return n;
    }
    n.listed = true;
    Json list;
    if (!sdl3::qmp("qom-list", "{\"path\": " + sdl3::json_quote(path) + "}", &list,
                   &n.error)) {
        return n;
    }
    for (const Json &item : list.items) {
        const Json *name = item.get("name");
        const Json *type = item.get("type");
        if (!name || !type) {
            continue;
        }
        if (is_child(type->text)) {
            /* child<TYPE>: show TYPE */
            n.children.emplace_back(name->text,
                                    type->text.substr(6, type->text.size() - 7));
        } else {
            Property p = {};
            p.name = name->text;
            p.type = type->text;
            n.props.push_back(p);
        }
    }
    return n;
}

void fetch(const std::string &path, Property &p)
{
    p.fetched = true;
    p.value = Json();
    p.ok = sdl3::qom_get(path, p.name, &p.value, &p.error);
    std::string text = p.ok ? (p.value.type == Json::String ? p.value.text : p.value.dump()) : "";
    snprintf(p.edit, sizeof(p.edit), "%s", text.c_str());
}

bool is_integer(const std::string &type)
{
    return type == "int" || type.compare(0, 4, "uint") == 0 || type.compare(0, 3, "int") == 0 ||
           type == "size";
}

void property_row(const std::string &path, Property &p)
{
    if (!p.fetched) {
        fetch(path, p);
    }
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::TextUnformatted(p.name.c_str());
    ImGui::TableNextColumn();
    ImGui::TextDisabled("%s", p.type.c_str());
    ImGui::TableNextColumn();
    ImGui::PushID(p.name.c_str());
    ImGui::SetNextItemWidth(-FLT_MIN);

    std::string error;
    if (!p.ok) {
        ImGui::TextDisabled("%s", p.error.c_str());
    } else if (p.value.type == Json::Bool) {
        bool v = p.value.boolean;
        if (ImGui::Checkbox("##v", &v)) {
            sdl3::qom_set(path, p.name, v ? "true" : "false", &error);
            fetch(path, p);
        }
    } else if (p.value.type == Json::Number || p.value.type == Json::String) {
        bool number = p.value.type == Json::Number;
        if (ImGui::InputText("##v", p.edit, sizeof(p.edit),
                             ImGuiInputTextFlags_EnterReturnsTrue |
                             (number && is_integer(p.type) ? ImGuiInputTextFlags_CharsDecimal
                                                           : 0))) {
            sdl3::qom_set(path, p.name, number ? std::string(p.edit) : sdl3::json_quote(p.edit),
                          &error);
            fetch(path, p);
        }
    } else {
        std::string text = p.value.dump();
        ImGui::TextWrapped("%s", text.c_str());
    }
    if (!error.empty()) {
        p.error = error;
        ImGui::SetTooltip("%s", error.c_str());
    }
    ImGui::PopID();
}

void object(const std::string &path, const std::string &name, const std::string &type)
{
    ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_SpanAvailWidth;
    if (path == "/") {
        flags |= ImGuiTreeNodeFlags_DefaultOpen;
    }
    bool open = ImGui::TreeNodeEx(path.c_str(), flags, "%s", name.c_str());
    if (!type.empty()) {
        ImGui::SameLine();
        ImGui::TextDisabled("%s", type.c_str());
    }
    if (!open) {
        return;
    }

    Node &n = node(path);
    if (!n.error.empty()) {
        ImGui::TextDisabled("%s", n.error.c_str());
    }
    for (const auto &child : n.children) {
        object(join(path, child.first), child.first, child.second);
    }
    if (!n.props.empty() &&
        ImGui::TreeNodeEx("##props", ImGuiTreeNodeFlags_SpanAvailWidth, "properties (%zu)",
                          n.props.size())) {
        if (ImGui::BeginTable("props", 3,
                              ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV |
                              ImGuiTableFlags_Resizable)) {
            ImGui::TableSetupColumn("name", ImGuiTableColumnFlags_WidthStretch, 1.0f);
            ImGui::TableSetupColumn("type", ImGuiTableColumnFlags_WidthStretch, 0.8f);
            ImGui::TableSetupColumn("value", ImGuiTableColumnFlags_WidthStretch, 1.6f);
            for (Property &p : n.props) {
                if (filter[0] && p.name.find(filter) == std::string::npos) {
                    continue;
                }
                property_row(path, p);
            }
            ImGui::EndTable();
        }
        ImGui::TreePop();
    }
    ImGui::TreePop();
}

} // namespace

void sdl3_qom_window(bool *open)
{
    if (!*open) {
        return;
    }
    ImGui::SetNextWindowSize(ImVec2(ImGui::GetFontSize() * 36, ImGui::GetFontSize() * 30),
                             ImGuiCond_FirstUseEver);
    if (!ImGui::Begin("QOM explorer", open)) {
        ImGui::End();
        return;
    }
    if (ImGui::Button("Refresh")) {
        nodes.clear();
    }
    ImGui::SameLine();
    ImGui::Checkbox("Auto refresh values", &auto_refresh);
    ImGui::SameLine();
    ImGui::SetNextItemWidth(-FLT_MIN);
    ImGui::InputTextWithHint("##filter", "filter properties", filter, sizeof(filter));

    /* Refetching values keeps the tree and what is open. */
    if (auto_refresh && ImGui::GetTime() - last_refresh > 0.5) {
        last_refresh = ImGui::GetTime();
        for (auto &entry : nodes) {
            for (Property &p : entry.second.props) {
                if (!ImGui::IsAnyItemActive()) {
                    p.fetched = false;
                }
            }
        }
    }

    ImGui::BeginChild("tree");
    object("/", "/", "");
    ImGui::EndChild();
    ImGui::End();
}
