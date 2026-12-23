import { Fragment, type ReactNode } from "react"

// Safe mini-markdown (no innerHTML): **bold**, _italic_, "- " bullets, [n] citations
function inline(s: string): ReactNode[] {
  const out: ReactNode[] = []
  const re = /\*\*(.+?)\*\*|(^|\s)_(.+?)_(?=\s|$)|\[(\d+)\]/g
  let last = 0
  let m: RegExpExecArray | null
  let i = 0
  while ((m = re.exec(s))) {
    out.push(s.slice(last, m.index))
    if (m[1]) out.push(<b key={i++}>{m[1]}</b>)
    else if (m[3]) out.push(<Fragment key={i++}>{m[2]}<i>{m[3]}</i></Fragment>)
    else out.push(<sup key={i++} className="font-medium text-primary">[{m[4]}]</sup>)
    last = m.index + m[0].length
  }
  out.push(s.slice(last))
  return out
}

export function Markdown({ text }: { text: string }) {
  return (
    <div className="flex flex-col gap-2 text-sm leading-relaxed">
      {text.split(/\n\n+/).map((block, bi) => {
        const lines = block.split("\n").filter((l) => l.trim())
        const bullets = lines.filter((l) => l.startsWith("- "))
        const head = lines.filter((l) => !l.startsWith("- "))
        return (
          <Fragment key={bi}>
            {head.length > 0 && <p>{inline(head.join(" "))}</p>}
            {bullets.length > 0 && (
              <ul className="flex list-disc flex-col gap-1 pl-5">
                {bullets.map((l, i) => <li key={i}>{inline(l.slice(2))}</li>)}
              </ul>
            )}
          </Fragment>
        )
      })}
    </div>
  )
}
