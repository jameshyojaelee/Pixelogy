// Registration marks and an eight-blade iris, drawn at the scale of the plate.
export function Optics() {
  return (
    <svg className="optics" aria-hidden="true" viewBox="-180 -120 360 240" fill="none" stroke="currentColor">
      <path opacity=".55" d="M-169 0h60M109 0h60M0-117v8M0 109v8M-164-5V5M164-5V5" />
      <circle r="104" opacity=".35" />
      <circle r="84" opacity=".65" />
      {Array.from({ length: 120 }, (_, i) => (
        <path
          key={i}
          transform={'rotate(' + i * 3 + ')'}
          d={i % 10 === 0 ? 'M0 -87v-13' : i % 5 === 0 ? 'M0 -91v-9' : 'M0 -96v-4'}
          opacity={i % 10 === 0 ? 1 : 0.55}
        />
      ))}
      <circle r="71" fill="var(--well)" />
      {Array.from({ length: 8 }, (_, i) => (
        <path
          key={i}
          transform={'rotate(' + i * 45 + ')'}
          d="M-12 -29H12L-25.3 -66.3A71 71 0 0 0 -64.81 -29Z"
          fill="var(--lift)"
        />
      ))}
      <path d="M-9 0H9M0-9V9" />
    </svg>
  )
}
