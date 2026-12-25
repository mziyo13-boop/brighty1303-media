-- Public feedback form: visitors may only INSERT. Nobody can read through the public API;
-- the owner reads entries in the Supabase dashboard (Table Editor > feedback).
create table public.feedback (
  id uuid primary key default gen_random_uuid(),
  created_at timestamptz not null default now(),
  kind text not null check (kind in ('complaint', 'idea', 'suggestion')),
  name text not null check (char_length(btrim(name)) between 2 and 80),
  phone text not null check (phone ~ '^\+?[0-9]{7,15}$'),
  message text not null check (char_length(btrim(message)) between 5 and 3000),
  status text not null default 'new' check (status in ('new', 'in progress', 'done'))
);
create index feedback_phone_created_idx on public.feedback (phone, created_at);

alter table public.feedback enable row level security;
revoke all on public.feedback from anon, authenticated;
grant insert (id, kind, name, phone, message) on public.feedback to anon;
create policy "visitors can submit" on public.feedback
  for insert to anon with check (status = 'new');

-- At most 5 entries per phone number per hour.
create schema if not exists private;
create function private.limit_feedback() returns trigger
language plpgsql security definer set search_path = '' as $$
begin
  if (select count(*) from public.feedback
      where phone = new.phone and created_at > now() - interval '1 hour') >= 5 then
    raise exception 'too many messages' using errcode = 'P0001';
  end if;
  return new;
end $$;
revoke all on function private.limit_feedback() from public;
create trigger limit_feedback before insert on public.feedback
  for each row execute function private.limit_feedback();
