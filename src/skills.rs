//! Skills: instructions for a kind of task, kept in the project. Each is a
//! directory with a `SKILL.md`, whose front matter gives its name and
//! description:
//!
//! ```text
//! .claude/skills/release/SKILL.md
//! ---
//! name: release
//! description: Cut a release. Use when asked to release or publish a version.
//! ---
//! 1. Bump the version in Cargo.toml …
//! ```
//!
//! Only the workspace's skills are found, never the user's own (in their
//! home directory): what the agent may be told to do is what the project
//! holds. Their names and descriptions go into the system prompt; the model
//! loads a skill's instructions with the `skill` tool, and the user with
//! `/name`.

use std::path::{Path, PathBuf};

use crate::tools::clip;

/// Where skills are, in the workspace: the first holding a name wins, in the
/// order of the instruction files (AGENTS.md, VCODE.md, CLAUDE.md)
pub const DIRS: [&str; 3] = [".agents/skills", ".vcode/skills", ".claude/skills"];

/// The file of a skill, in its directory
const FILE: &str = "SKILL.md";

/// Skills found at most
const MAX_SKILLS: usize = 100;
/// Characters of a description kept at most (the limit of the format)
const MAX_DESCRIPTION: usize = 1024;
/// Characters of a description in the system prompt at most
const PROMPT_DESCRIPTION: usize = 300;
/// Bytes of a skill's instructions given at once at most
const MAX_BODY: usize = 24_000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Skill {
    pub name: String,
    pub description: String,
    /// its directory, relative to the workspace
    pub dir: PathBuf,
}

impl Skill {
    /// Its `SKILL.md`, relative to the workspace
    pub fn file(&self) -> PathBuf {
        self.dir.join(FILE)
    }
}

/// The skills of the workspace at `root`, by name
pub fn find(root: &Path) -> Vec<Skill> {
    let mut skills: Vec<Skill> = Vec::new();
    for dir in DIRS {
        let Ok(rd) = std::fs::read_dir(root.join(dir)) else {
            continue;
        };
        let mut entries: Vec<_> = rd.filter_map(Result::ok).map(|e| e.file_name()).collect();
        entries.sort();
        for entry in entries {
            let dir = Path::new(dir).join(entry);
            // not a directory, or no SKILL.md in it
            let Ok(text) = std::fs::read_to_string(root.join(&dir).join(FILE)) else {
                continue;
            };
            let Some(skill) = parse(&text, dir) else {
                continue;
            };
            if !skills.iter().any(|s| s.name == skill.name) {
                skills.push(skill);
            }
        }
    }
    skills.sort_by(|a, b| a.name.cmp(&b.name));
    skills.truncate(MAX_SKILLS);
    skills
}

/// The skill of a `SKILL.md` in `dir`: None without a description, or with
/// a name that isn't one word
fn parse(text: &str, dir: PathBuf) -> Option<Skill> {
    let (fields, _) = front_matter(text)?;
    let field = |k: &str| fields.iter().find(|(f, _)| f == k).map(|(_, v)| v.clone());
    let name = field("name")
        .filter(|n| !n.is_empty())
        .or_else(|| Some(dir.file_name()?.to_string_lossy().into_owned()))?;
    let description = field("description").filter(|d| !d.is_empty())?;
    valid_name(&name).then(|| Skill {
        name,
        description: clip(&description, MAX_DESCRIPTION),
        dir,
    })
}

/// Letters, digits, `-`, `_` and `.`: a name `/name` can be typed as
fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && !name.starts_with('.')
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

/// The top-level fields of the YAML front matter, each on one line, and the
/// text after it. Enough YAML for skills: plain, quoted and block (`|`, `>`)
/// scalars; what is nested under a field (`metadata:`) is that field's.
fn front_matter(text: &str) -> Option<(Vec<(String, String)>, &str)> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut lines = text.split_inclusive('\n');
    if lines.next()?.trim_end() != "---" {
        return None;
    }
    let mut at = text.len() - lines.clone().map(str::len).sum::<usize>();
    let mut fields: Vec<(String, Vec<String>)> = Vec::new();
    let mut closed = false;
    for line in lines {
        at += line.len();
        let line = line.trim_end();
        if line == "---" || line == "..." {
            closed = true;
            break;
        }
        if line.trim_start().starts_with('#') || line.trim().is_empty() {
            continue;
        }
        if line.starts_with(|c: char| c.is_whitespace()) {
            if let Some((_, value)) = fields.last_mut() {
                value.push(line.trim().to_string());
            }
            continue;
        }
        if let Some((key, value)) = line.split_once(':') {
            fields.push((key.trim().to_string(), vec![value.trim().to_string()]));
        }
    }
    if !closed {
        return None;
    }
    let fields = fields.into_iter().map(|(k, v)| (k, scalar(&v))).collect();
    Some((fields, &text[at..]))
}

/// A field's lines as one line of text
fn scalar(lines: &[String]) -> String {
    let mut lines = lines.iter().map(String::as_str);
    let first = lines.next().unwrap_or_default();
    // a block scalar's header: `|`, `>-`, `|2`…
    let block = first.starts_with(['|', '>'])
        && first[1..]
            .chars()
            .all(|c| matches!(c, '-' | '+') || c.is_ascii_digit());
    let joined = std::iter::once(if block { "" } else { first })
        .chain(lines)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    let unquoted = match joined.as_bytes() {
        [b'"', .., b'"'] => joined[1..joined.len() - 1]
            .replace("\\\"", "\"")
            .replace("\\\\", "\\"),
        [b'\'', .., b'\''] => joined[1..joined.len() - 1].replace("''", "'"),
        _ => joined,
    };
    unquoted.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// A skill's instructions: its `SKILL.md` without the front matter, cut if
/// too long (the rest is for read_file)
pub fn instructions(root: &Path, skill: &Skill) -> std::io::Result<String> {
    let text = std::fs::read_to_string(root.join(skill.file()))?;
    let body = front_matter(&text).map_or(text.as_str(), |(_, b)| b).trim();
    if body.len() <= MAX_BODY {
        return Ok(body.to_string());
    }
    let mut end = MAX_BODY;
    while !body.is_char_boundary(end) {
        end -= 1;
    }
    let line = body[..end].lines().count();
    Ok(format!(
        "{}\n[… cut: read the rest of {} from line {line} with read_file]",
        &body[..end],
        skill.file().display()
    ))
}

/// A skill loaded: its instructions, and where its files are (`dir` as the
/// tools see it). Paths in the instructions are relative to its directory.
pub fn loaded(skill: &Skill, dir: &str, instructions: &str) -> String {
    format!(
        "<skill name=\"{}\" directory=\"{dir}\">\nThe skill's own files (scripts, references) \
         are in {dir}. Commands still run in the working directory, and the files they make \
         are there.\n\n{instructions}\n</skill>",
        skill.name
    )
}

/// The skill typed as `/name args`, if `line` is that
pub fn typed<'a>(skills: &'a [Skill], line: &'a str) -> Option<(&'a Skill, &'a str)> {
    let rest = line.trim().strip_prefix('/')?;
    let (name, args) = rest.split_once(char::is_whitespace).unwrap_or((rest, ""));
    let skill = skills.iter().find(|s| s.name == name)?;
    Some((skill, args.trim()))
}

/// The message to the model for `/name args`: the skill's instructions, to
/// follow for `args`
pub fn message(root: &Path, skill: &Skill, args: &str) -> Result<String, String> {
    let text = instructions(root, skill)
        .map_err(|e| format!("skill {}: {}: {e}", skill.name, skill.file().display()))?;
    let dir = skill.dir.display().to_string();
    let ask = if args.is_empty() {
        "Follow the instructions of this skill.".to_string()
    } else {
        format!("Follow the instructions of this skill for this: {args}")
    };
    Ok(format!(
        "I'm using the skill {}.\n\n{}\n\n{ask}",
        skill.name,
        loaded(skill, &dir, &text)
    ))
}

/// The skills in a system prompt: for an agent that loads them with the
/// skill tool, or for the pilot, whose subagents do
pub fn section(skills: &[Skill], pilot: bool) -> String {
    if skills.is_empty() {
        return String::new();
    }
    let intro = if pilot {
        "The project has skills: instructions for particular kinds of tasks. Your subagents can \
         load them with their skill tool: when a task matches a skill's description, name the \
         skill in the subagent's prompt and tell it to load it first."
    } else {
        "The project has skills: instructions for particular kinds of tasks. When a request \
         matches a skill's description, call skill with its name before anything else, then \
         follow its instructions."
    };
    let mut s = format!("\n# Skills\n{intro}\n");
    for k in skills {
        s.push_str(&format!(
            "- {}: {}\n",
            k.name,
            clip(&k.description, PROMPT_DESCRIPTION)
        ));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn workspace(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "vcode-skills-{name}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn put(root: &Path, path: &str, text: &str) {
        let path = root.join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }

    #[test]
    fn front_matter_scalars() {
        let text = "---\nname: \"release\"\ndescription: >-\n  Cut a release.\n  Use when asked\n\n  to publish.\nlicense: MIT\nmetadata:\n  author: me\n---\n# Release\n\nSteps\n";
        let (fields, body) = front_matter(text).unwrap();
        assert_eq!(
            fields,
            [
                ("name".to_string(), "release".to_string()),
                (
                    "description".to_string(),
                    "Cut a release. Use when asked to publish.".to_string()
                ),
                ("license".to_string(), "MIT".to_string()),
                ("metadata".to_string(), "author: me".to_string()),
            ]
        );
        assert_eq!(body, "# Release\n\nSteps\n");
        let (fields, _) = front_matter("---\r\ndescription: 'it''s: here'\r\n---\r\nbody").unwrap();
        assert_eq!(fields[0].1, "it's: here");
        assert!(front_matter("no front matter").is_none());
        assert!(front_matter("---\nname: x\n").is_none());
    }

    #[test]
    fn found_in_the_workspace() {
        let root = workspace("find");
        put(
            &root,
            ".claude/skills/release/SKILL.md",
            "---\nname: release\ndescription: Claude's release.\n---\nfrom claude\n",
        );
        put(
            &root,
            ".agents/skills/rel/SKILL.md",
            "---\nname: release\ndescription: The agents' release.\n---\nfrom agents\n",
        );
        // the directory's name when there is none in the front matter
        put(
            &root,
            ".vcode/skills/db-migrate/SKILL.md",
            "---\ndescription: Write a migration.\n---\nsteps\n",
        );
        // no description, a name that can't be typed, no SKILL.md, a file
        put(
            &root,
            ".claude/skills/nodesc/SKILL.md",
            "---\nname: nodesc\n---\nx\n",
        );
        put(
            &root,
            ".claude/skills/bad/SKILL.md",
            "---\nname: two words\ndescription: d\n---\n",
        );
        put(&root, ".claude/skills/empty/README.md", "x");
        put(&root, ".claude/skills/loose.md", "x");
        let skills = find(&root);
        let names: Vec<_> = skills.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, ["db-migrate", "release"]);
        assert_eq!(skills[1].description, "The agents' release.");
        assert_eq!(skills[1].dir, Path::new(".agents/skills/rel"));
        assert_eq!(instructions(&root, &skills[1]).unwrap(), "from agents");
        assert!(find(&root.join("nowhere")).is_empty());
    }

    #[test]
    fn typed_and_sent() {
        let root = workspace("typed");
        put(
            &root,
            ".claude/skills/review/SKILL.md",
            "---\nname: review\ndescription: Review a change.\n---\nRun scripts/check.sh.\n",
        );
        let skills = find(&root);
        assert!(typed(&skills, "/clear").is_none());
        assert!(typed(&skills, "review this").is_none());
        let (skill, args) = typed(&skills, "/review  the parser\n").unwrap();
        assert_eq!(args, "the parser");
        let m = message(&root, skill, args).unwrap();
        assert!(m.contains("directory=\".claude/skills/review\""), "{m}");
        assert!(m.contains("Run scripts/check.sh."), "{m}");
        assert!(m.ends_with("for this: the parser"), "{m}");
        let (_, args) = typed(&skills, "/review").unwrap();
        assert!(
            message(&root, skill, args)
                .unwrap()
                .ends_with("this skill.")
        );
        let s = section(&skills, false);
        assert!(s.contains("- review: Review a change.\n"), "{s}");
        assert!(section(&[], false).is_empty());
    }

    #[test]
    fn long_instructions_are_cut() {
        let root = workspace("long");
        let body = "a line of the skill\n".repeat(2000);
        put(
            &root,
            ".claude/skills/big/SKILL.md",
            &format!("---\ndescription: big\n---\n{body}"),
        );
        let skills = find(&root);
        let text = instructions(&root, &skills[0]).unwrap();
        assert!(text.len() < MAX_BODY + 200);
        assert!(text.contains("read the rest of .claude/skills/big/SKILL.md from line"));
    }
}
