import { useRef } from 'react'
type RangeProps = {
  name: string
  value: number
  min: number
  max: number
  step?: number
  set: (v: number, gesture?: symbol) => void
}

export function Range({ name, set, ...props }: RangeProps) {
  const gesture = useRef<symbol | undefined>(undefined)
  const end = () => {
    gesture.current = undefined
  }
  return (
    <input
      {...props}
      aria-label={name}
      type="range"
      onPointerDown={() => {
        gesture.current = Symbol()
      }}
      onPointerUp={end}
      onPointerCancel={end}
      onBlur={end}
      onKeyDown={end}
      onChange={(e) => set(+e.target.value, gesture.current)}
    />
  )
}

export function Slider(props: RangeProps) {
  const { name, value } = props
  return (
    <label className="slider">
      {name}
      <Range {...props} />
      <output>{Number(value.toFixed(3))}</output>
    </label>
  )
}

